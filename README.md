# Customer Support Ticket Auto-Triage System

## Project Objective
The objective of this project is to automate the classification of customer support tickets into predefined categories such as Bug Report, Feature Request, Technical Issue, Billing Inquiry, and Account Management. This helps reduce manual effort and improves response time in customer support systems.

## Dataset
The dataset consists of historical customer support tickets with the following fields:
- Ticket_ID
- Subject
- Description
- Category (Target Variable)
- Priority
- Timestamp

## Approach
1. Combined the Subject and Description fields to create a single textual input.
2. Converted text data into numerical features using TF-IDF Vectorization.
3. Trained a Logistic Regression classifier for multi-class text classification.
4. Evaluated the model using accuracy.
5. Saved the trained model and vectorizer for reuse.
6. Built a prediction script to classify new incoming tickets.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression

## How to Run the Project

### 1. Install dependencies
```bash
pip install pandas scikit-learn

2. Train the model
python train_model.py

3. Predict ticket category
python predict_ticket.py

Output

The system predicts the category of a support ticket, for example:

Input: "I was charged extra for my subscription and need refund"

Output: Billing Inquiry

Conclusion

This project demonstrates an effective NLP-based machine learning solution for automating customer support ticket triage. The system can be extended with larger datasets, APIs, and deployment for real-world use.