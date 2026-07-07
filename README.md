<h1 align="center">Virtual Painter</h1>

<p align="center">
    <img src="https://img.shields.io/badge/Python-3.x-blue.svg">
    <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg">
    <img src="https://img.shields.io/badge/MediaPipe-Hand%20Tracking-orange.svg">
    <img src="https://img.shields.io/badge/License-MIT-red.svg">
</p>

A real-time **virtual drawing application** built with **Python**, **OpenCV**, and **MediaPipe**. The system tracks hand landmarks from a webcam and allows users to paint on a virtual canvas using intuitive hand gestures without requiring any physical input device.

## Overview

The application follows the following workflow:

1. **Video Capture** – Acquire live frames from the webcam.
2. **Hand Tracking** – Detect and track hand landmarks using MediaPipe.
3. **Gesture Recognition** – Recognize predefined hand gestures for drawing and color selection.
4. **Virtual Painting** – Draw on a virtual canvas and overlay the drawing on the live camera feed.
5. **Output Recording** – Save the painting session as a video.

## Gesture Controls

### 🔹 Selection Mode

Raise the **index finger** and **middle finger**.

- Select brush colors from the toolbar.
- Switch between drawing and eraser modes.

### 🔹 Drawing Mode

Bring the **thumb** and **index finger** close together.

- Draw continuously on the virtual canvas.
- The drawing is rendered in real time while the gesture is maintained.

## Technologies Used

### 🔹 OpenCV

- Webcam video capture
- Image processing
- Drawing primitives
- Frame compositing
- Video recording

### 🔹 MediaPipe Hands

- Real-time hand detection
- 21 hand landmark estimation
- 3D hand landmark tracking
- Robust hand tracking under different poses

### 🔹 NumPy

- Canvas creation
- Image manipulation
- Efficient array operations

## Results

<p align="center">
    <img src="./assets/demo.gif" alt="Virtual Painter Demo" width="800">
</p>
