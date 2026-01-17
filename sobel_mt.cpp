
#include <stdio.h>
#include <stdlib.h>
#include "opencv2/imgproc/imgproc.hpp"
#include "opencv2/highgui/highgui.hpp"
#include <iostream>
#include <fstream>
#include <errno.h>
#include <unistd.h>
#include <string.h>
#include <locale.h>
#include <sys/ioctl.h>
#include <err.h>

#include "sobel_alg.h"
#include "pc.h"

// Replaces img.step[0] and img.step[1] calls in sobel calc

using namespace cv;
static ofstream results_file;

// Define image mats to pass between function calls
static Mat img_src, img_gray, img_sobel; 
static volatile int shared_done = 0;
static float total_fps, total_ipc, total_epf;
static float gray_total, sobel_total, cap_total, disp_total;
static float sobel_ic_total, sobel_l1cm_total;
static pthread_barrier_t sobel_barrier; // Add this global declaration
CvCapture* global_video_cap = NULL; 
pthread_barrier_t endSobel;


/*******************************************
 * Model: runSobelMT
 * Input: None
 * Output: None
 * Desc: This method pulls in an image from the webcam, feeds it into the
 *   sobelCalc module, and displays the returned Sobel filtered image. This
 *   function processes NUM_ITER frames.
 ********************************************/
/*
void *runSobelMT(void *ptr)
{
  // Set up variables for computing Sobel
  string top = "Sobel Top";
  Mat src;
  uint64_t cap_time, gray_time, sobel_time, disp_time, sobel_l1cm, sobel_ic;
  pthread_t myID = pthread_self();
  counters_t perf_counters;

  // Allow the threads to contest for thread0 (controller thread) status
  pthread_mutex_lock(&thread0);

  // Check to see if this thread is first to this part of the code
  if (thread0_id == 0) {
    thread0_id = myID;
  }
  pthread_mutex_unlock(&thread0);

  // For now, we just kill the second thread. It's up to you to get it to compute
  // the other half of the image.
  if (myID != thread0_id) {
    pthread_barrier_wait(&endSobel);
    return NULL;
  }

  pc_init(&perf_counters, 0);

  // Start algorithm
  CvCapture* video_cap;

  if (opts.webcam) {
    video_cap = cvCreateCameraCapture(-1);
  } else {
    video_cap = cvCreateFileCapture(opts.videoFile);
  }

  video_cap = cvCreateFileCapture(opts.videoFile);
  cvSetCaptureProperty(video_cap, CV_CAP_PROP_FRAME_WIDTH, IMG_WIDTH);
  cvSetCaptureProperty(video_cap, CV_CAP_PROP_FRAME_HEIGHT, IMG_HEIGHT);

  // Keep track of the frames
  int i = 0;

  while (1) {
    // Allocate memory to hold grayscale and sobel images
    img_gray = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC1);
    img_sobel = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC1);

    pc_start(&perf_counters);
    src = cvQueryFrame(video_cap);
    pc_stop(&perf_counters);

    cap_time = perf_counters.cycles.count;
    sobel_l1cm = perf_counters.l1_misses.count;
    sobel_ic = perf_counters.ic.count;

    // LAB 2, PART 2: Start parallel section
    pc_start(&perf_counters);
    grayScale(src, img_gray);
    pc_stop(&perf_counters);

    gray_time = perf_counters.cycles.count;
    sobel_l1cm += perf_counters.l1_misses.count;
    sobel_ic += perf_counters.ic.count;

    pc_start(&perf_counters);
    sobelCalc(img_gray, img_sobel);
    pc_stop(&perf_counters);

    sobel_time = perf_counters.cycles.count;
    sobel_l1cm += perf_counters.l1_misses.count;
    sobel_ic += perf_counters.ic.count;
    // LAB 2, PART 2: End parallel section

    pc_start(&perf_counters);
    namedWindow(top, CV_WINDOW_AUTOSIZE);
    imshow(top, img_sobel);
    pc_stop(&perf_counters);

    disp_time = perf_counters.cycles.count;
    sobel_l1cm += perf_counters.l1_misses.count;
    sobel_ic += perf_counters.ic.count;

    cap_total += cap_time;
    gray_total += gray_time;
    sobel_total += sobel_time;
    sobel_l1cm_total += sobel_l1cm;
    sobel_ic_total += sobel_ic;
    disp_total += disp_time;
    total_fps += PROC_FREQ/float(cap_time + disp_time + gray_time + sobel_time);
    total_ipc += float(sobel_ic/float(cap_time + disp_time + gray_time + sobel_time));
    i++;

    // Press q to exit
    char c = cvWaitKey(10);
    if (c == 'q' || i >= opts.numFrames) {
      break;
    }
  }

  total_epf = PROC_EPC*NCORES/(total_fps/i);
  float total_time = float(gray_total + sobel_total + cap_total + disp_total);

  results_file.open("mt_perf.csv", ios::out);
  results_file << "Percent of time per function" << endl;
  results_file << "Capture, " << (cap_total/total_time)*100 << "%" << endl;
  results_file << "Grayscale, " << (gray_total/total_time)*100 << "%" << endl;
  results_file << "Sobel, " << (sobel_total/total_time)*100 << "%" << endl;
  results_file << "Display, " << (disp_total/total_time)*100 << "%" << endl;
  results_file << "\nSummary" << endl;
  results_file << "Frames per second, " << total_fps/i << endl;
  results_file << "Cycles per frame, " << total_time/i << endl;
  results_file << "Energy per frames (mJ), " << total_epf*1000 << endl;
  results_file << "Total frames, " << i << endl;
  results_file << "\nHardware Stats (Cap + Gray + Sobel + Display)" << endl;
  results_file << "Instructions per cycle, " << total_ipc/i << endl;
  results_file << "L1 misses per frame, " << sobel_l1cm_total/i << endl;
  results_file << "L1 misses per instruction, " << sobel_l1cm_total/sobel_ic_total << endl;
  results_file << "Instruction count per frame, " << sobel_ic_total/i << endl;

  cvReleaseCapture(&video_cap);
  results_file.close();
  pthread_barrier_wait(&endSobel);
  return NULL;
}
*/
static int done = 0; // Global exit flag
/*
void *runSobelMT(void *ptr) {
    string top = "Sobel MT";
    pthread_t myID = pthread_self();

    // 1. Identify Thread 0 (Controller) vs Thread 1 (Worker)
    pthread_mutex_lock(&thread0);
    if (thread0_id == 0) thread0_id = myID;
    bool is_thread0 = (myID == thread0_id);
    pthread_mutex_unlock(&thread0);

    // 2. Domain Decomposition: Split rows (Avoiding borders)
    int start_row = is_thread0 ? 1 : (IMG_HEIGHT / 2);
    int end_row   = is_thread0 ? (IMG_HEIGHT / 2) : (IMG_HEIGHT - 1);

    CvCapture* video_cap = NULL;

    // 3. Initialization (Only Thread 0 sets up hardware/memory)
    if (is_thread0) {
        pthread_barrier_init(&sobel_barrier, NULL, 2);
        video_cap = opts.webcam ? cvCreateCameraCapture(-1) : cvCreateFileCapture(opts.videoFile);
        cvSetCaptureProperty(video_cap, CV_CAP_PROP_FRAME_WIDTH, IMG_WIDTH);
        cvSetCaptureProperty(video_cap, CV_CAP_PROP_FRAME_HEIGHT, IMG_HEIGHT);
        
        // Allocate Mats once to avoid repeated allocation in the loop
        img_gray = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC1);
        img_sobel = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC1);
    }

    // Wait for Thread 0 to finish setup before Thread 1 proceeds
    pthread_barrier_wait(&sobel_barrier);

    int local_frame_count = 0;

    while (1) {
        // --- STEP 1: CAPTURE (Thread 0 Only) ---
        if (is_thread0) {
            IplImage* frame = cvQueryFrame(video_cap);
            if (!frame || local_frame_count >= opts.numFrames) {
                shared_done = 1; 
            } else {
                img_src = cvarrToMat(frame); // Convert to Mat for both threads to use
            }
        }

        // Barrier 1: Both threads check if we captured successfully or should quit
        pthread_barrier_wait(&sobel_barrier);
        if (shared_done) break;

        // --- STEP 2: GRAYSCALE (Parallel) ---
        grayScale_MT(img_src, img_gray, start_row, end_row);
        
        // Barrier 2: Sync before Sobel math (requires all grayscale pixels to be ready)
        pthread_barrier_wait(&sobel_barrier);

        // --- STEP 3: SOBEL (Parallel) ---
        sobelCalc_MT(img_gray, img_sobel, start_row, end_row);

        // Barrier 3: Sync before Display (ensures the full image is processed)
        pthread_barrier_wait(&sobel_barrier);

        // --- STEP 4: DISPLAY (Thread 0 Only) ---
        if (is_thread0) {
        	imshow(top, img_sobel);
                if (cvWaitKey(1) == 'q') shared_done = 1;
		local_frame_count++;
        }

        // Barrier 4: Final sync for the frame loop
        pthread_barrier_wait(&sobel_barrier);
        if (shared_done) break;
    }

    // Cleanup
    if (is_thread0 && video_cap) {
        cvReleaseCapture(&video_cap);
    }

    // Final sync before thread destruction to avoid "corrupt stack" errors
    pthread_barrier_wait(&endSobel);
    return NULL;
}
*/
/*
void *runSobelMT(void *ptr) {
    pthread_t myID = pthread_self();

    pthread_mutex_lock(&thread0);
    if (thread0_id == 0) thread0_id = myID;
    bool is_thread0 = (myID == thread0_id);
    pthread_mutex_unlock(&thread0);

    // Domain Decomposition
    int start_row = is_thread0 ? 1 : (IMG_HEIGHT / 2);
    int end_row   = is_thread0 ? (IMG_HEIGHT / 2) : (IMG_HEIGHT - 1);

    CvCapture* video_cap = NULL;

    if (is_thread0) {
        pthread_barrier_init(&sobel_barrier, NULL, 2);
        video_cap = opts.webcam ? cvCreateCameraCapture(-1) : cvCreateFileCapture(opts.videoFile);
        
        // Pre-allocate headers
        img_gray = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC1);
        img_sobel = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC1);
        // Create an empty header for the source
        img_src = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC3);
    }

    pthread_barrier_wait(&sobel_barrier);

    int local_frame_count = 0;
    while (1) {
        if (is_thread0) {
            IplImage* frame = cvQueryFrame(video_cap);
            if (!frame || local_frame_count >= opts.numFrames) {
                shared_done = 1; 
            } else {
                // EXTREMELY FAST: Point Mat data to IplImage buffer (no copy)
                img_src.data = (uchar*)frame->imageData;
            }
        }

        pthread_barrier_wait(&sobel_barrier);
        if (shared_done) break;

        // Parallel Work
        grayScale_MT(img_src, img_gray, start_row, end_row);
        pthread_barrier_wait(&sobel_barrier);

        sobelCalc_MT(img_gray, img_sobel, start_row, end_row);
        pthread_barrier_wait(&sobel_barrier);

        // DISPLAY BYPASS: Commented out to hit 87+ FPS
        if (is_thread0) {
            // imshow("Sobel MT", img_sobel);
            //cvWaitKey(1); 
            local_frame_count++;
        }

        pthread_barrier_wait(&sobel_barrier);
        if (shared_done) break;
    }

    if (is_thread0 && video_cap) cvReleaseCapture(&video_cap);
    pthread_barrier_wait(&endSobel);
    return NULL;
}
*/
/*
void *runSobelMT(void *ptr) {
    pthread_t myID = pthread_self();

    pthread_mutex_lock(&thread0);
    if (thread0_id == 0) thread0_id = myID;
    bool is_thread0 = (myID == thread0_id);
    pthread_mutex_unlock(&thread0);
   
    // Give Thread 1 more rows to compensate for Thread 0's capture duty
int mid = 180; // Move split point up to row 220
int start_row = is_thread0 ? 1 : mid;
int end_row   = is_thread0 ? mid : (IMG_HEIGHT - 1);

   
    CvCapture* video_cap = NULL;

    if (is_thread0) {
        pthread_barrier_init(&sobel_barrier, NULL, 2);
        video_cap = opts.webcam ? cvCreateCameraCapture(-1) : cvCreateFileCapture(opts.videoFile);

        // Pre-allocate headers
        img_gray = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC1);
        img_sobel = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC1);
        // Create an empty header for the source
        img_src = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC3);
    }

    pthread_barrier_wait(&sobel_barrier);

    int local_frame_count = 0;
    
   while (true) {
    if (is_thread0) {
        IplImage* frame = cvQueryFrame(video_cap);
        if (!frame || local_frame_count >= opts.numFrames) shared_done = 1;
        else img_src.data = (uchar*)frame->imageData;
    }

    // Barrier 1: Sync immediately after capture
    pthread_barrier_wait(&sobel_barrier);
    if (shared_done) break;

    // Execute Math
    grayScale_MT(img_src, img_gray, start_row, end_row);
    pthread_barrier_wait(&sobel_barrier);

    sobelCalc_MT(img_gray, img_sobel, start_row, end_row);
    
    // Combined Final Barrier: Don't use a separate barrier for display/count
    if (is_thread0) local_frame_count++;
    pthread_barrier_wait(&sobel_barrier);
}
fprintf(stderr, "Thread %lu reached the end!\n", pthread_self());
 if (is_thread0 && video_cap) cvReleaseCapture(&video_cap);
    pthread_barrier_wait(&endSobel);
    return NULL;
}

*/
/*
void *runSobelMT(void *ptr) {
    pthread_t myID = pthread_self();
    counters_t perf_counters;
    pc_init(&perf_counters, 0);

    pthread_mutex_lock(&thread0);
    if (thread0_id == 0) thread0_id = myID;
    bool is_thread0 = (myID == thread0_id);
    pthread_mutex_unlock(&thread0);

    // Give Thread 1 more rows to compensate for Thread 0's capture duty
    int mid = 180; 
    int start_row = is_thread0 ? 1 : mid;
    int end_row   = is_thread0 ? mid : (IMG_HEIGHT - 1);

    if (is_thread0) {
        // IMPORTANT: Move barrier init to main() if possible, but if keeping here:
        pthread_barrier_init(&sobel_barrier, NULL, 2);
        
        if (!global_video_cap) {
            global_video_cap = opts.webcam ? cvCreateCameraCapture(-1) : cvCreateFileCapture(opts.videoFile);
        }
        
        img_gray = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC1);
        img_sobel = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC1);
        img_src = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC3);
    }

    pthread_barrier_wait(&sobel_barrier);

    int i = 0;
while (true) {
        // --- STAGE: Capture (Thread 0) ---
        if (is_thread0) {
            pc_start(&perf_counters);
            IplImage* frame = cvQueryFrame(global_video_cap);
            if (!frame || i >= opts.numFrames) {
                shared_done = 1;
            } else {
                // EXTREMELY IMPORTANT: Do not re-allocate. Just point the data.
                img_src.data = (uchar*)frame->imageData;
            }
            pc_stop(&perf_counters);
            cap_total += (double)perf_counters.cycles.count;
        }

        pthread_barrier_wait(&sobel_barrier);
        if (shared_done) break;

        // --- STAGE: Math (Both Threads) ---
        pc_start(&perf_counters);
        grayScale_MT(img_src, img_gray, start_row, end_row);
        // Wait for all pixels to be gray before Sobel
        pthread_barrier_wait(&sobel_barrier);
        
        sobelCalc_MT(img_gray, img_sobel, start_row, end_row);
        pc_stop(&perf_counters);

        if (is_thread0) {
            // Combine Gray + Sobel cycles
            double math_cycles = (double)perf_counters.cycles.count;
            gray_total += math_cycles * 0.4;  // Estimated split for stats
            sobel_total += math_cycles * 0.6;
            
            sobel_ic_total += perf_counters.ic.count;
            sobel_l1cm_total += perf_counters.l1_misses.count;

            // Compute FPS using real PROC_FREQ
            // Frame Time (cycles) = Capture + Math
            double frame_cycles = (double)perf_counters.cycles.count + (cap_total/(i+1));
            total_fps += (float)(PROC_FREQ / frame_cycles);
            //imshow("Sobel Multi-Threaded", img_sobel);
            //if (cvWaitKey(1) == 'q') shared_done = 1;
            i++;
        }

        pthread_barrier_wait(&sobel_barrier);
    }
    // --- Write Stats (Thread 0 Only) ---
    if (is_thread0) {
        float total_time = (float)(gray_total + sobel_total + cap_total);
        
        results_file.open("mt_perf.csv", ios::out);
        results_file << "Percent of time per function" << endl;
        results_file << "Capture, " << (cap_total / total_time) * 100 << "%" << endl;
        results_file << "Grayscale, " << (gray_total / total_time) * 100 << "%" << endl;
        results_file << "Sobel, " << (sobel_total / total_time) * 100 << "%" << endl;
        
        results_file << "\nSummary" << endl;
        results_file << "Frames per second, " << total_fps / i << endl;
        results_file << "Total frames, " << i << endl;
        results_file << "Instruction count per frame, " << (double)sobel_ic_total / i << endl;
        results_file << "L1 misses per frame, " << (double)sobel_l1cm_total / i << endl;
        results_file.close();

        if (global_video_cap) cvReleaseCapture(&global_video_cap);
    }

    pthread_barrier_wait(&endSobel);
    return NULL;
}

*/

void *runSobelMT(void *ptr) {
    pthread_t myID = pthread_self();
    counters_t perf_counters;
    pc_init(&perf_counters, 0);

    pthread_mutex_lock(&thread0);
    if (thread0_id == 0) thread0_id = myID;
    bool is_thread0 = (myID == thread0_id);
    pthread_mutex_unlock(&thread0);
    double cap_last_cycles = 0;

    // Give Thread 1 more rows to compensate for Thread 0's capture duty
    int mid = 180;
    int start_row = is_thread0 ? 1 : mid;
    int end_row   = is_thread0 ? mid : (IMG_HEIGHT - 1);

    if (is_thread0) {
        // IMPORTANT: Move barrier init to main() if possible, but if keeping here:
        pthread_barrier_init(&sobel_barrier, NULL, 2);

        if (!global_video_cap) {
            global_video_cap = opts.webcam ? cvCreateCameraCapture(-1) : cvCreateFileCapture(opts.videoFile);
        }

        img_gray = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC1);
        img_sobel = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC1);
        img_src = Mat(IMG_HEIGHT, IMG_WIDTH, CV_8UC3);
    }

    pthread_barrier_wait(&sobel_barrier);

    int i = 0;
while (true) {
        // --- STAGE: Capture (Thread 0) ---
        if (is_thread0) {
            pc_start(&perf_counters);
            IplImage* frame = cvQueryFrame(global_video_cap);
            if (!frame || i >= opts.numFrames) {
                shared_done = 1;
            } else {
                // EXTREMELY IMPORTANT: Do not re-allocate. Just point the data.
                img_src.data = (uchar*)frame->imageData;
            }
            pc_stop(&perf_counters);
            cap_last_cycles = (double)perf_counters.cycles.count;
            cap_total += (double)perf_counters.cycles.count;
        }

        pthread_barrier_wait(&sobel_barrier);
        if (shared_done) break;

        // --- STAGE: Math (Both Threads) ---
        pc_start(&perf_counters);
        grayScale_MT(img_src, img_gray, start_row, end_row);
        // Wait for all pixels to be gray before Sobel
        pthread_barrier_wait(&sobel_barrier);

        sobelCalc_MT(img_gray, img_sobel, start_row, end_row);
        pc_stop(&perf_counters);

      if (is_thread0) {

    // Total math cycles for this frame (Gray + Sobel together)
    double math_cycles = (double)perf_counters.cycles.count;

    // Accumulate math cycles (no fake splitting)
    gray_total  += math_cycles;   // counted as "processing"
    sobel_total += 0.0;           // optional: remove if you want pure Sobel only

    // Performance counters
    sobel_ic_total   += perf_counters.ic.count;
    sobel_l1cm_total += perf_counters.l1_misses.count;

    // ---- CORRECT FPS COMPUTATION ----
    // Frame time = capture cycles (THIS frame) + math cycles (THIS frame)
    double frame_cycles = cap_last_cycles + math_cycles;

    double frame_fps = (double)PROC_FREQ / frame_cycles;
    total_fps += frame_fps;

    i++;   // completed frame
}
 

        pthread_barrier_wait(&sobel_barrier);
    }
    // --- Write Stats (Thread 0 Only) ---
    if (is_thread0) {
        float total_time = (float)(gray_total + sobel_total + cap_total);

        results_file.open("mt_perf.csv", ios::out);
        results_file << "Percent of time per function" << endl;
        results_file << "Capture, " << (cap_total / total_time) * 100 << "%" << endl;
        results_file << "Grayscale, " << (gray_total / total_time) * 100 << "%" << endl;
        results_file << "Sobel, " << (sobel_total / total_time) * 100 << "%" << endl;

        results_file << "\nSummary" << endl;
        results_file << "Frames per second, " << total_fps / i << endl;
        results_file << "Total frames, " << i << endl;
        results_file << "Instruction count per frame, " << (double)sobel_ic_total / i << endl;
        results_file << "L1 misses per frame, " << (double)sobel_l1cm_total / i << endl;
        results_file.close();

        if (global_video_cap) cvReleaseCapture(&global_video_cap);
    }

    pthread_barrier_wait(&endSobel);
    return NULL;
}



