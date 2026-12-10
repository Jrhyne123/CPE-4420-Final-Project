// Combined implementation: vectorization-oriented kernels and no phase barrier.
#include "edge_detection.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define FRAMES 1000
#define WIDTH 3840
#define HEIGHT 2160
#define BENCHMARK_FRAME_INDEX 1000

class Barrier {
public:
    explicit Barrier(unsigned count) : count_(count), waiting_(count) {}
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        const unsigned generation = generation_;
        if (--waiting_ == 0) { waiting_ = count_; ++generation_; condition_.notify_all(); }
        else condition_.wait(lock, [&] { return generation != generation_; });
    }
private:
    unsigned count_, waiting_, generation_ = 0;
    std::mutex mutex_;
    std::condition_variable condition_;
};

struct Options {
    std::string input;
    unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    unsigned iterations = FRAMES;
    bool all = false, noDisplay = false;
};

static bool parseUnsigned(const char* text, unsigned& result) {
    try {
        std::size_t used = 0;
        const unsigned long value = std::stoul(text, &used, 10);
        if (used != std::string(text).size() || value == 0 ||
            value > std::numeric_limits<unsigned>::max()) return false;
        result = static_cast<unsigned>(value);
        return true;
    } catch (...) { return false; }
}

static bool parseOptions(int argc, char* argv[], Options& options) {
    for (int i = 1; i < argc; ++i) {
        const std::string argument(argv[i]);
        if (argument == "--input" && i + 1 < argc) options.input = argv[++i];
        else if (argument == "--threads" && i + 1 < argc &&
                 parseUnsigned(argv[++i], options.threads)) {}
        else if (argument == "--iterations" && i + 1 < argc) {
            const std::string value(argv[++i]);
            if (value == "all") options.all = true;
            else if (!parseUnsigned(value.c_str(), options.iterations)) return false;
        } else if (argument == "--no-display") options.noDisplay = true;
        else return false;
    }
    return !options.input.empty() && !(options.all && options.noDisplay);
}

static std::uint64_t checksum(const cv::Mat& image) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x) {
            hash ^= image.ptr<uchar>(y)[x]; hash *= 1099511628211ULL;
        }
    return hash;
}

// Separate restrict-qualified buffers and simple indexed loops enable auto-vectorization.
static void grayscaleRows(const cv::Mat& color, cv::Mat& gray, int first, int last) {
    for (int y = first; y < last; ++y) {
        const uchar* __restrict__ source = color.ptr<uchar>(y);
        uchar* __restrict__ destination = gray.ptr<uchar>(y);
        for (std::size_t x = 0, width = static_cast<std::size_t>(color.cols); x < width; ++x) {
            const std::size_t bgr = 3 * x;
            destination[x] = static_cast<uchar>((54 * source[bgr + 2] +
                183 * source[bgr + 1] + 19 * source[bgr]) >> 8);
        }
    }
}

static void sobelRows(const cv::Mat& gray, cv::Mat& output, int first, int last) {
    for (int y = std::max(first, 1); y < std::min(last, gray.rows - 1); ++y) {
        const uchar* __restrict__ top = gray.ptr<uchar>(y - 1);
        const uchar* __restrict__ middle = gray.ptr<uchar>(y);
        const uchar* __restrict__ bottom = gray.ptr<uchar>(y + 1);
        uchar* __restrict__ destination = output.ptr<uchar>(y);
        for (std::size_t x = 1, width = static_cast<std::size_t>(gray.cols); x + 1 < width; ++x) {
            const int gx = -top[x - 1] + top[x + 1] - 2 * middle[x - 1] +
                           2 * middle[x + 1] - bottom[x - 1] + bottom[x + 1];
            const int gy = -top[x - 1] - 2 * top[x] - top[x + 1] + bottom[x - 1] +
                           2 * bottom[x] + bottom[x + 1];
            destination[x] = static_cast<uchar>(std::min(std::abs(gx) + std::abs(gy), 255));
        }
    }
}

class Processor {
public:
    Processor(unsigned requested, int rows)
        : count_(std::min(std::max(requested, 1u), static_cast<unsigned>(rows))),
          begin_(count_ + 1), complete_(count_ + 1) {
        workers_.reserve(count_);
        for (unsigned i = 0; i < count_; ++i)
            workers_.emplace_back(&Processor::worker, this,
                static_cast<int>(static_cast<long long>(i) * rows / count_),
                static_cast<int>(static_cast<long long>(i + 1) * rows / count_));
    }
    ~Processor() {
        if (!finished_.exchange(true)) { begin_.wait(); for (auto& worker : workers_) worker.join(); }
    }
    void process(const cv::Mat& input, cv::Mat& output) {
        input_ = &input; output_ = &output; output.setTo(0);
        begin_.wait(); complete_.wait();
    }
    unsigned count() const { return count_; }
private:
    void worker(int first, int last) {
        cv::Mat localGray;
        while (true) {
            begin_.wait();
            if (finished_.load()) return;
            const int haloFirst = std::max(first - 1, 0);
            const int haloLast = std::min(last + 1, input_->rows);
            const cv::Mat source = input_->rowRange(haloFirst, haloLast);
            cv::Mat destination = output_->rowRange(haloFirst, haloLast);
            localGray.create(source.rows, source.cols, CV_8UC1);
            grayscaleRows(source, localGray, 0, localGray.rows);
            sobelRows(localGray, destination, first - haloFirst, last - haloFirst);
            complete_.wait();
        }
    }
    const unsigned count_;
    Barrier begin_, complete_;
    std::vector<std::thread> workers_;
    const cv::Mat* input_ = nullptr;
    cv::Mat* output_ = nullptr;
    std::atomic<bool> finished_{false};
};

int main(int argc, char* argv[]) {
    Options options;
    if (!parseOptions(argc, argv, options)) {
        std::cerr << "Usage: " << argv[0] << " --input <video-file> [--threads <count>] [--iterations <count|all>] [--no-display]\n";
        return 1;
    }
    cv::VideoCapture video(options.input);
    cv::Mat frame;
    if (!video.isOpened() || (options.noDisplay && !video.set(cv::CAP_PROP_POS_FRAMES, BENCHMARK_FRAME_INDEX)) ||
        !video.read(frame) || frame.type() != CV_8UC3) return 1;
    cv::Mat resized, output(cv::Size(WIDTH, HEIGHT), CV_8UC1);
    cv::resize(frame, resized, output.size());
    Processor processor(options.threads, output.rows);
    if (options.noDisplay) {
        video.release();
        for (unsigned i = 0; i < options.iterations; ++i) processor.process(resized, output);
        std::cout << "Benchmark executable: " << argv[0] << "\nConfiguration: " << output.cols << 'x' << output.rows
                  << ", CV_8UC3 input, grayscale + Sobel, video frame " << BENCHMARK_FRAME_INDEX
                  << "\nWorker threads: " << options.threads << "\nIterations: " << options.iterations
                  << "\nChecksum: " << checksum(output) << '\n';
        return 0;
    }
    unsigned frames = 0; double seconds = 0.0;
    while (options.all || frames < options.iterations) {
        cv::resize(frame, resized, output.size());
        const auto start = std::chrono::steady_clock::now();
        processor.process(resized, output);
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        ++frames; cv::imshow("Sobel Edge Detection", output);
        if (cv::waitKey(1) >= 0 || !video.read(frame)) break;
    }
    if (frames) cv::imwrite("combined_final_sobel.png", output);
    std::cout << std::fixed << std::setprecision(4) << "Executable: " << argv[0]
              << "\nWorker threads: " << options.threads << " (active: " << processor.count() << ")"
              << "\nFrames processed: " << frames << "\nTotal processing time: " << seconds << " s\n";
    if (frames) std::cout << "Average processing time: " << seconds * 1000.0 / frames << " ms/frame\n";
    std::cout << "FPS: " << frames/seconds << '\n';
}
