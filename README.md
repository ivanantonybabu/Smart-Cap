
# Smart Cap – An AI-Based Assistive Cap

Smart Cap is an AI-powered wearable assistive system designed to help people with visual difficulties better understand their surroundings. The project combines embedded systems, computer vision, optical character recognition (OCR), and text-to-speech technology to provide auditory assistance through headphones.

A camera mounted on a cap captures the user's surroundings, allowing the system to identify objects, recognise printed text, and communicate the information through audio feedback.

## Key Features

- **Real-Time Object Detection:** Identifies common objects in the user's surroundings using YOLO.
- **Object Colour Identification:** Detects and announces the colours of selected objects.
- **Text Recognition:** Uses PaddleOCR to recognise printed text from books, documents, and other materials.
- **Text-to-Speech:** Converts recognised objects and text into spoken audio using Piper TTS.
- **Dual Operating Modes:** Supports Object Detection Mode and Text Reading Mode, with mode switching through headphone controls.

## Hardware Components

- Raspberry Pi 5
- Logitech C270 USB Camera
- Acer Predator Laptop for AI processing
- Soundcore Q20i Bluetooth Headphones
- Portable Power Supply

## Technologies Used

- Python
- OpenCV
- YOLO (Ultralytics)
- PaddleOCR
- Piper Text-to-Speech
- Raspberry Pi
- TCP/IP Socket Communication
- Linux

## Project Structure

```text
Smart-Cap/
├── README.md
├── LICENSE
├── requirements.txt
├── src/
├── tests/
├── scripts/
├── docs/
└── archive/
```

## Project Objective

The primary objective of Smart Cap is to explore an affordable, wearable assistive technology solution that converts visual information into audio feedback. By integrating object detection and text recognition into a single system, the project aims to make everyday visual information more accessible.

## Future Improvements

- Improve real-time detection performance and response speed.
- Enhance OCR accuracy under different lighting conditions.
- Optimise the system for more compact and independent operation.
- Explore additional assistive features and improved user interaction.

## Note

Smart Cap is a prototype developed for educational and assistive-technology exploration. It is not a replacement for prescribed vision aids, mobility tools, or professional assistance.
