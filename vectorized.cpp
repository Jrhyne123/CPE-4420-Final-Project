/**********************************************************************************************************************
 * File: vectorized.cpp
 *
 * Description: Provides timing and an output frame for grayscale conversion and sobel filtering. Can use either .at() or .ptr() addressing
 *
 * Author: Jack Rhyne
 *
 * Revisions:
 *
 *  9/7/2026: File opening and frame display implemented
 *  9/8/2026: Grayscale processing and sobel filtering added
 *  9/15/2026: Implemented Grayscale and Gradient approximations to optimize performance
 *  9/25/2026: Adjusted main() to benchmark only image processing time and added a sobel_ptr function to test pixel access methods
 *  9/29/2026: Added adjustable image resolution and output to file for comparison
 *  10/22/2026: Implemented persistent threads to compute pixel values in parallel
 *  11/9/2026: Added configurable benchmark mode to exclude decoding/displaying video frames from measurements
 * 
 * Usage:
 * ./vectorized --input <video file> --threads <count>
 *                  --iterations <count> --no-display(optional)
 * 
 * Allowable Frame Sizes for reference:
 * 3840x2160
 * 2560x1440
 * 1920x1080
 * 1280x720
 ********************************************************************************************************************/

#include "edge_detection.h"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <stdexcept>

#define FRAMES 1000  // Number of frames to process for the benchmark.
#define WIDTH 3840 //image width
#define HEIGHT 2160 //image height
#define BENCHMARK_FRAME_INDEX 1000 // Zero-based video frame used by benchmark mode.

/*----------------------------------------------------------------------------------
 *  Class: ThreadBarrier
 *
 *  Description: A reusable barrier for the grayscale/Sobel phase transition.
 *---------------------------------------------------------------------------------*/
class ThreadBarrier {
public:
    /*----------------------------------------------------------------------------
     * Function: ThreadBarrier
     * Description: Initializes a reusable barrier for the supplied number of
     *              participating threads.
     *----------------------------------------------------------------------------*/
    explicit ThreadBarrier(unsigned int participantCount)
        : participantCount_(participantCount), remaining_(participantCount) {}

    /*----------------------------------------------------------------------------
     * Function: wait
     * Description: Blocks until every barrier participant arrives, then releases
     *              all participants for the next synchronization phase.
     *----------------------------------------------------------------------------*/
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        const unsigned int generation = generation_;

        if (--remaining_ == 0) {
            ++generation_;
            remaining_ = participantCount_;
            condition_.notify_all();
            return;
        }

        condition_.wait(lock, [this, generation] { return generation_ != generation; });
    }

private:
    const unsigned int participantCount_;
    unsigned int remaining_;
    unsigned int generation_ = 0;
    std::mutex mutex_;
    std::condition_variable condition_;
};

/*----------------------------------------------------------------------------------
 *  Function: openVideo
 *
 *  Description: Opens a video file for reading with OpenCV.
 *  Parameters: fileName - path to the input video.
 *              video    - capture object to initialize.
 *  Returns: true when the video was opened; otherwise false.
 *---------------------------------------------------------------------------------*/
bool openVideo(const std::string& fileName, cv::VideoCapture& video) {
    video.open(fileName);
    if (video.isOpened()) {
        return true;
    }

    std::cerr << "Could not open video: " << fileName << '\n';
    return false;
}

/*----------------------------------------------------------------------------------
 *  Function: readFrame
 *
 *  Description: Reads the next frame from an opened video file.
 *  Parameters: video - opened capture object.
 *              frame - destination for the decoded frame.
 *  Returns: true when a frame was decoded; otherwise false.
 *---------------------------------------------------------------------------------*/
bool readFrame(cv::VideoCapture& video, cv::Mat& frame) {
    return video.read(frame);
}

namespace {

struct ProgramOptions {
    std::string inputFile;
    unsigned int threadCount = std::max(1u, std::thread::hardware_concurrency());
    unsigned int iterations = FRAMES;
    bool processAllFrames = false;
    bool noDisplay = false;
};

/*----------------------------------------------------------------------------------
 *  Function: printUsage
 *
 *  Description: Writes the command-line syntax to standard error.
 *  Parameters: executable - name or path used to invoke the program.
 *---------------------------------------------------------------------------------*/
void printUsage(const char* executable) {
    std::cerr << "Usage: " << executable
              << " --input <video-file> [--threads <count>]"
                 " [--iterations <count|all>] [--no-display]\n";
}

/*----------------------------------------------------------------------------------
 *  Function: parsePositiveUnsigned
 *
 *  Description: Parses a command-line value as a nonzero unsigned integer.
 *  Parameters: value  - null-terminated numeric text to parse.
 *              result - receives the parsed value on success.
 *  Returns: true for a valid positive value that fits in unsigned int; otherwise
 *           false.
 *---------------------------------------------------------------------------------*/
bool parsePositiveUnsigned(const char* value, unsigned int& result) {
    try {
        std::size_t parsedCharacters = 0;
        const unsigned long parsedValue = std::stoul(value, &parsedCharacters, 10);
        if (parsedCharacters != std::string(value).size() || parsedValue == 0 ||
            parsedValue > std::numeric_limits<unsigned int>::max()) {
            return false;
        }
        result = static_cast<unsigned int>(parsedValue);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

/*----------------------------------------------------------------------------------
 *  Function: parseOptions
 *
 *  Description: Parses and validates the command-line options.
 *  Parameters: argc    - number of command-line arguments.
 *              argv    - command-line argument values.
 *              options - receives the selected benchmark configuration.
 *  Returns: true when all required options are valid; otherwise false.
 *---------------------------------------------------------------------------------*/
bool parseOptions(int argc, char* argv[], ProgramOptions& options) {
    for (int argumentIndex = 1; argumentIndex < argc; ++argumentIndex) {
        const std::string argument(argv[argumentIndex]);

        if (argument == "--no-display") {
            options.noDisplay = true;
        } else if (argument == "--input" && argumentIndex + 1 < argc) {
            options.inputFile = argv[++argumentIndex];
        } else if (argument == "--threads" && argumentIndex + 1 < argc) {
            if (!parsePositiveUnsigned(argv[++argumentIndex], options.threadCount)) {
                std::cerr << "--threads must be a positive integer.\n";
                return false;
            }
        } else if (argument == "--iterations" && argumentIndex + 1 < argc) {
            const std::string iterationValue(argv[++argumentIndex]);
            if (iterationValue == "all") {
                options.processAllFrames = true;
            } else if (!parsePositiveUnsigned(iterationValue.c_str(), options.iterations)) {
                std::cerr << "--iterations must be a positive integer or 'all'.\n";
                return false;
            }
        } else if (argument == "--help" || argument == "-h") {
            return false;
        } else {
            std::cerr << "Unknown or incomplete argument: " << argument << '\n';
            return false;
        }
    }

    if (options.inputFile.empty()) {
        std::cerr << "--input is required.\n";
        return false;
    }
    if (options.noDisplay && options.processAllFrames) {
        std::cerr << "--iterations all is only available when displaying video output.\n";
        return false;
    }
    return true;
}

/*----------------------------------------------------------------------------------
 *  Function: imageChecksum
 *
 *  Description: Computes a 64-bit FNV-1a hash over the output pixels in row-major order
 *  Parameters: image - 8-bit, single-channel image to inspect.
 *  Returns: a 64-bit FNV-1a hash
 *---------------------------------------------------------------------------------*/
std::uint64_t imageChecksum(const cv::Mat& image) {
    if (image.type() != CV_8UC1) {
        throw std::invalid_argument("checksum expects a CV_8UC1 image");
    }

    std::uint64_t hash = 14695981039346656037ULL;
    constexpr std::uint64_t prime = 1099511628211ULL;

    for (int y = 0; y < image.rows; ++y) {
        const std::uint8_t* row = image.ptr<std::uint8_t>(y);
        for (int x = 0; x < image.cols; ++x) {
            hash ^= row[x];
            hash *= prime;
        }
    }

    return hash;
}

}  // namespace

/*----------------------------------------------------------------------------------
 *  Function: convert_rows_to_grayscale
 *
 *  Description: Converts the half-open row range [firstRow, lastRow) to
 *               grayscale.
 *  Parameters: colorImage - BGR source image.
 *              grayImage  - single-channel destination image.
 *              firstRow   - first row in the assigned range, inclusive.
 *              lastRow    - first row after the assigned range, exclusive.
 *---------------------------------------------------------------------------------*/
void convert_rows_to_grayscale(const cv::Mat& colorImage,
                               cv::Mat& grayImage,
                               int firstRow,
                               int lastRow) {
    // The processor supplies distinct input and output buffers.
    for (int row = firstRow; row < lastRow; ++row) {
        const uchar* __restrict__ colorRow = colorImage.ptr<uchar>(row);
        uchar* __restrict__ grayRow = grayImage.ptr<uchar>(row);

        for (std::size_t column = 0, width = static_cast<std::size_t>(colorImage.cols); column < width; ++column) {
            const std::size_t offset = 3 * column;
            grayRow[column] = static_cast<uchar>(
                (54 * colorRow[offset + 2] + 183 * colorRow[offset + 1]
                 + 19 * colorRow[offset]) >> 8);
        }
    }
}

/*----------------------------------------------------------------------------------
 *  Function: sobel_rows
 *
 *  Description: Applies Sobel to the half-open row range [firstRow, lastRow).
 *               The global one-pixel border is left unchanged (zero).
 *  Parameters: grayImage  - single-channel grayscale source image.
 *              sobelImage - single-channel gradient destination image.
 *              firstRow   - first assigned row, inclusive.
 *              lastRow    - first row after the assigned range, exclusive.
 *---------------------------------------------------------------------------------*/
void sobel_rows(const cv::Mat& grayImage,
                cv::Mat& sobelImage,
                int firstRow,
                int lastRow) {
    const int sobelFirstRow = std::max(firstRow, 1);
    const int sobelLastRow = std::min(lastRow, grayImage.rows - 1);

    // The grayscale input and Sobel output are separate buffers.
    for (int row = sobelFirstRow; row < sobelLastRow; ++row) {
        const uchar* topRow = grayImage.ptr<uchar>(row - 1);
        const uchar* middleRow = grayImage.ptr<uchar>(row);
        const uchar* bottomRow = grayImage.ptr<uchar>(row + 1);
        uchar* __restrict__ outputRow = sobelImage.ptr<uchar>(row);

        for (std::size_t column = 1, width = static_cast<std::size_t>(grayImage.cols); column + 1 < width; ++column) {
            const int gx = -topRow[column - 1] + topRow[column + 1]
                         - 2 * middleRow[column - 1] + 2 * middleRow[column + 1]
                         - bottomRow[column - 1] + bottomRow[column + 1];

            const int gy = -topRow[column - 1] - 2 * topRow[column] - topRow[column + 1]
                         + bottomRow[column - 1] + 2 * bottomRow[column] + bottomRow[column + 1];

            outputRow[column] = static_cast<uchar>(
                std::min(std::abs(gx) + std::abs(gy), 255));
        }
    }
}

/*----------------------------------------------------------------------------------
 *  Class: PersistentFrameProcessor
 *
 *  Description: Creates worker threads once and reuses them for every frame. Each
 *               worker owns a contiguous row segment and waits at phase barriers
 *               so Sobel begins only after all grayscale data is available.
 *---------------------------------------------------------------------------------*/
class PersistentFrameProcessor {
public:
    /*----------------------------------------------------------------------------
     * Function: PersistentFrameProcessor
     * Description: Creates persistent workers and assigns each a contiguous set
     *              of image rows.
     * Parameters: requestedThreadCount - requested number of worker threads.
     *             frameRows            - number of rows in each input frame.
     *----------------------------------------------------------------------------*/
    PersistentFrameProcessor(unsigned int requestedThreadCount, int frameRows)
        : workerCount_(std::min(std::max(requestedThreadCount, 1u),
                                static_cast<unsigned int>(frameRows))),
          frameBeginBarrier_(workerCount_ + 1),
          grayscaleCompleteBarrier_(workerCount_ + 1),
          sobelBeginBarrier_(workerCount_ + 1),
          frameCompleteBarrier_(workerCount_ + 1) {
        workers_.reserve(workerCount_);

        for (unsigned int worker = 0; worker < workerCount_; ++worker) {
            const int firstRow = static_cast<int>(
                (static_cast<long long>(worker) * frameRows) / workerCount_);
            const int lastRow = static_cast<int>(
                (static_cast<long long>(worker + 1) * frameRows) / workerCount_);
            workers_.emplace_back(&PersistentFrameProcessor::workerLoop, this,
                                  firstRow, lastRow);
        }
    }

    PersistentFrameProcessor(const PersistentFrameProcessor&) = delete;
    PersistentFrameProcessor& operator=(const PersistentFrameProcessor&) = delete;

    /*----------------------------------------------------------------------------
     * Function: workerCount
     * Description: Reports the number of worker threads actually created.
     * Returns: active worker-thread count.
     *----------------------------------------------------------------------------*/
    unsigned int workerCount() const {
        return workerCount_;
    }

    /*----------------------------------------------------------------------------
     * Function: ~PersistentFrameProcessor
     * Description: Stops and joins worker threads if they have not already been
     *              stopped explicitly.
     *----------------------------------------------------------------------------*/
    ~PersistentFrameProcessor() {
        finish();
    }

    /*----------------------------------------------------------------------------
     * Function: processFrame
     * Description: Runs parallel grayscale conversion followed by Sobel filtering
     *              using the processor's persistent worker threads.
     * Parameters: inputFrame  - BGR frame to process.
     *             grayBuffer  - reusable grayscale output buffer.
     *             sobelBuffer - reusable Sobel output buffer.
     *----------------------------------------------------------------------------*/
    void processFrame(const cv::Mat& inputFrame,
                      cv::Mat& grayBuffer,
                      cv::Mat& sobelBuffer) {
        CV_Assert(inputFrame.type() == CV_8UC3);
        CV_Assert(grayBuffer.type() == CV_8UC1 && grayBuffer.size() == inputFrame.size());
        CV_Assert(sobelBuffer.type() == CV_8UC1 && sobelBuffer.size() == inputFrame.size());

        inputFrame_ = &inputFrame;
        grayBuffer_ = &grayBuffer;
        sobelBuffer_ = &sobelBuffer;

        // Release all workers into grayscale and wait for every row to finish.
        frameBeginBarrier_.wait();
        grayscaleCompleteBarrier_.wait();

        // Initialize the border before releasing workers into the Sobel phase.
        sobelBuffer.setTo(0);
        sobelBeginBarrier_.wait();

        // A completed frame means every worker has finished Sobel processing.
        frameCompleteBarrier_.wait();
    }

    /*----------------------------------------------------------------------------
     * Function: finish
     * Description: Signals idle worker threads to exit and joins them. Safe to
     *              call more than once.
     *----------------------------------------------------------------------------*/
    void finish() {
        if (finished_.exchange(true)) {
            return;
        }

        // All workers are waiting for the next frame once processFrame returns.
        frameBeginBarrier_.wait();
        for (std::thread& worker : workers_) {
            worker.join();
        }
    }

private:
    /*----------------------------------------------------------------------------
     * Function: workerLoop
     * Description: Waits for work, processes its assigned rows through the
     *              grayscale and Sobel phases, then repeats until shutdown.
     * Parameters: firstRow - first assigned row, inclusive.
     *             lastRow  - first row after the assigned range, exclusive.
     *----------------------------------------------------------------------------*/
    void workerLoop(int firstRow, int lastRow) {
        while (true) {
            frameBeginBarrier_.wait();
            if (finished_.load()) {
                return;
            }

            convert_rows_to_grayscale(*inputFrame_, *grayBuffer_,
                                      firstRow, lastRow);
            // Once every worker reaches this barrier, adjacent grayscale rows
            // are available for Sobel reads at segment boundaries.
            grayscaleCompleteBarrier_.wait();

            sobelBeginBarrier_.wait();
            sobel_rows(*grayBuffer_, *sobelBuffer_, firstRow, lastRow);
            frameCompleteBarrier_.wait();
        }
    }

    const unsigned int workerCount_;
    ThreadBarrier frameBeginBarrier_;
    ThreadBarrier grayscaleCompleteBarrier_;
    ThreadBarrier sobelBeginBarrier_;
    ThreadBarrier frameCompleteBarrier_;
    std::vector<std::thread> workers_;
    const cv::Mat* inputFrame_ = nullptr;
    cv::Mat* grayBuffer_ = nullptr;
    cv::Mat* sobelBuffer_ = nullptr;
    std::atomic<bool> finished_{false};
};

/*----------------------------------------------------------------------------------
 *  Function: main
 *
 *  Description: Runs either the normal video-processing display path or the
 *               fixed-frame benchmark selected by --no-display.
 *  Parameters: argc - number of command-line arguments.
 *              argv - command-line argument values.
 *  Returns: 0 on successful completion; 1 for invalid input or setup failures.
 *---------------------------------------------------------------------------------*/
int main(int argc, char* argv[]) {
    ProgramOptions options;
    if (!parseOptions(argc, argv, options)) {
        printUsage(argv[0]);
        return 1;
    }

    cv::VideoCapture video;
    if (!openVideo(options.inputFile, video)) {
        return 1;
    }

    // Benchmark mode uses a non-introductory representative frame; normal mode
    // starts with the first frame and continues through the video.
    if (options.noDisplay &&
        !video.set(cv::CAP_PROP_POS_FRAMES, BENCHMARK_FRAME_INDEX)) {
        std::cerr << "Could not seek to benchmark frame "
                  << BENCHMARK_FRAME_INDEX << ".\n";
        return 1;
    }

    // Decode the selected frame to establish the reusable buffer dimensions.
    cv::Mat frame;
    if (!readFrame(video, frame)) {
        std::cerr << "Could not read "
                  << (options.noDisplay ? "benchmark frame " : "the first frame ")
                  << (options.noDisplay ? std::to_string(BENCHMARK_FRAME_INDEX) : "")
                  << " from the video.\n";
        return 1;
    }
    if (frame.type() != CV_8UC3) {
        std::cerr << "Video frames must be BGR images.\n";
        return 1;
    }

    // Allocate all reusable image buffers and worker threads once.
    const cv::Size testSize(WIDTH, HEIGHT);
    cv::Mat resizedFrame;
    cv::resize(frame, resizedFrame, testSize, 0.0, 0.0, cv::INTER_LINEAR);
    const cv::Size frameSize = resizedFrame.size();
    cv::Mat grayBuffer(frameSize, CV_8UC1);
    cv::Mat sobelBuffer(frameSize, CV_8UC1);

    // Worker threads are created once and reused for every iteration.
    PersistentFrameProcessor processor(options.threadCount, frameSize.height);

    if (options.noDisplay) {
        // Benchmark mode deliberately uses one input frame and has no I/O,
        // display, file output, or printing inside this repeated loop.
        video.release();
        for (unsigned int iteration = 0; iteration < options.iterations; ++iteration) {
            processor.processFrame(resizedFrame, grayBuffer, sobelBuffer);
        }

        const std::uint64_t checksum = imageChecksum(sobelBuffer);

        std::cout << std::fixed << std::setprecision(4);
        std::cout << "Benchmark executable: " << argv[0] << '\n';
        std::cout << "Configuration: " << frameSize.width << 'x' << frameSize.height
                  << ", CV_8UC3 input, grayscale + Sobel, video frame "
                  << BENCHMARK_FRAME_INDEX << '\n';
        std::cout << "Worker threads: " << options.threadCount << '\n';
        std::cout << "Iterations: " << options.iterations << '\n';
        std::cout << "Checksum: " << checksum << '\n';
        return 0;
    }

    unsigned int framesProcessed = 0;
    double totalSeconds = 0.0;
    while (options.processAllFrames || framesProcessed < options.iterations) {
        if (frame.type() != CV_8UC3) {
            std::cerr << "Video frame " << (framesProcessed + 1)
                      << " is not a BGR image.\n";
            return 1;
        }

        cv::resize(frame, resizedFrame, testSize, 0.0, 0.0, cv::INTER_LINEAR);
        const auto frameStart = std::chrono::steady_clock::now();
        processor.processFrame(resizedFrame, grayBuffer, sobelBuffer);
        const auto frameEnd = std::chrono::steady_clock::now();
        totalSeconds += std::chrono::duration<double>(frameEnd - frameStart).count();
        ++framesProcessed;

        cv::imshow("Sobel Edge Detection", sobelBuffer);
        if (cv::waitKey(1) >= 0) {
            break;
        }

        if (!readFrame(video, frame)) {
            break;
        }
    }
    video.release();
    cv::destroyAllWindows();

    if (framesProcessed > 0) {
        cv::imwrite("vectorized_final_sobel.png", sobelBuffer);
    }

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Executable: " << argv[0] << '\n';
    std::cout << "Worker threads: " << options.threadCount
              << " (active: " << processor.workerCount() << ")\n";
    std::cout << "Frames processed: " << framesProcessed << '\n';
    std::cout << "Total processing time: " << totalSeconds << " s\n";
    if (framesProcessed > 0) {
        std::cout << "Average processing time: "
                  << (totalSeconds * 1000.0 / static_cast<double>(framesProcessed))
                  << " ms/frame\n";
        std::cout << "FPS: " << framesProcessed/totalSeconds << '\n';
    }
    

    return 0;
}
