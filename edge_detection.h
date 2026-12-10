/************************************************************************************
 * File: edge_detection.h
 *
 * Description: Header file for edge_detection.cpp
 *
 * Author: Jack Rhyne
 *
 * Revision History:
 *
 *********************************************************************************/
#ifndef _EDGE_DETECTION_H
#define _EDGE_DETECTION_H

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <iostream>
#include <string>
#include <cmath>
#include <chrono>

bool openVideo(const std::string& fileName, cv::VideoCapture& video);

bool readFrame(cv::VideoCapture& video, cv::Mat& frame);

cv::Mat convert_to_grayscale(const cv::Mat& colorImage);

cv::Mat sobel(const cv::Mat& grayImage);

cv::Mat processFrame(cv::Mat& frame);

void displayFrame(const std::string& windowName, const cv::Mat& frame);

bool keyWasPressed(int delayMs);

#endif //- _EDGE_DETECTION_H
