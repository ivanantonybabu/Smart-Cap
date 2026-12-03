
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

