/**********************************************************************************************************************
 * File: compare_output_frames.cpp
 *
 * Description: Compares two single-channel output images pixel by pixel. Reports
 *              the number of differing pixels and the total absolute difference.
 *
 * Author: Jack Rhyne
 * 
 * Usage: ./compare_output_frames <first-image> <second-image>
 ********************************************************************************************************************/

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <first-image> <second-image>\n";
        return 1;
    }

    const cv::Mat firstImage = cv::imread(argv[1], cv::IMREAD_UNCHANGED);
    const cv::Mat secondImage = cv::imread(argv[2], cv::IMREAD_UNCHANGED);

    if (firstImage.empty() || secondImage.empty()) {
        std::cerr << "Could not read one or both image files.\n";
        return 1;
    }

    if (firstImage.size() != secondImage.size() ||
        firstImage.type() != secondImage.type()) {
        std::cerr << "Images must have the same dimensions and pixel type.\n";
        return 1;
    }

    if (firstImage.type() != CV_8UC1) {
        std::cerr << "This program expects single-channel 8-bit grayscale images.\n";
        return 1;
    }

    std::uint64_t differingPixels = 0;
    std::uint64_t totalAbsoluteDifference = 0;
    int maximumAbsoluteDifference = 0;

    for (int row = 0; row < firstImage.rows; ++row) {
        const uchar* firstRow = firstImage.ptr<uchar>(row);
        const uchar* secondRow = secondImage.ptr<uchar>(row);

        for (int column = 0; column < firstImage.cols; ++column) {
            const int difference = std::abs(
                static_cast<int>(firstRow[column]) -
                static_cast<int>(secondRow[column]));

            if (difference != 0) {
                ++differingPixels;
                totalAbsoluteDifference += static_cast<std::uint64_t>(difference);
                maximumAbsoluteDifference = std::max(maximumAbsoluteDifference, difference);
            }
        }
    }

    std::cout << "Pixels compared: " << firstImage.total() << '\n';
    std::cout << "Differing pixels: " << differingPixels << '\n';
    std::cout << "Total absolute pixel difference: "
              << totalAbsoluteDifference << '\n';
    std::cout << "Maximum absolute pixel difference: "
              << maximumAbsoluteDifference << '\n';

    return differingPixels == 0 ? 0 : 2;
}

