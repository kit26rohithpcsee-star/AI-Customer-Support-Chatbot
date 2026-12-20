# AI Customer Support Chatbot

An intent-based AI customer support chatbot developed in C++11. It uses TF-IDF features (word unigrams and bigrams) and a multinomial logistic regression classifier to identify common customer questions and return prepared responses.

## Features
- Recognizes nine intents: greeting, order status, refund, cancel order, payment issue, account help, product information, human agent, and goodbye.
- Converts text into TF-IDF features.
- Classifies messages using softmax (multinomial logistic) regression.
- Uses a confidence threshold and fallback response when confidence is low.
- Includes a simple evaluation report and sample conversation.

## Requirements
- A C++ compiler that supports C++11 (for example, g++).

## Compile
```bash
g++ -std=c++11 -O2 -o chatbot chatbot.cpp
```

## Run
On Linux/macOS:
```bash
./chatbot
```
On Windows (MinGW):
```bash
chatbot.exe
```

## Project files
- `chatbot.cpp` — complete C++ source code.
- `report.pdf` — project report.

## Notes
This is an educational prototype with a small hand-written dataset. It does not connect to a live order database or payment system. The refund and payment timeframes in the sample responses are demonstration text, not real service guarantees.
