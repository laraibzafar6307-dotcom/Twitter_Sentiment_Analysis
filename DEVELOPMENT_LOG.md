# Development Log – Twitter Sentiment Analysis

## Project Development History

### Phase 1: Project Setup
- Created the project directory.
- Configured Python virtual environment.
- Installed required Python libraries.
- Added the Twitter US Airline Sentiment dataset.

### Phase 2: Data Exploration
- Inspected the dataset using Pandas.
- Identified the text and sentiment columns.
- Checked missing values and duplicate records.
- Removed 36 duplicate records.
- Final dataset contains 14,604 records.

### Phase 3: Text Preprocessing
Implemented text cleaning techniques:
- Lowercase conversion
- URL removal
- Mention removal
- Hashtag symbol removal
- Unnecessary character removal
- Whitespace normalization

### Phase 4: Model Development
- Implemented TF-IDF for feature extraction.
- Used Logistic Regression for classification.
- Applied an 80/20 train-test split.
- Used stratified sampling.
- Used 10,000 maximum TF-IDF features.
- Applied unigram and bigram feature extraction.

### Phase 5: Model Experiments

Several Logistic Regression configurations were tested and compared.

| Experiment | Configuration | Accuracy |
|---|---|---:|
| 1 | Initial Logistic Regression | 78.95% |
| 2 | Balanced class weights | 76.58% |
| 3 | C = 1.0 | 79.60% |
| 4 | C = 2.0 | 79.97% |
| 5 | C = 3.0 | 80.21% |
| 6 | C = 5.0 | 79.84% |
| 7 | C = 10.0 | 79.25% |

**Final Model Selection:**
- Selected Logistic Regression with C = 3.0.
- Class weights: None.
- Final accuracy: 80.21%.
- Macro Precision: 78%.
- Macro Recall: 70%.
- Macro F1-Score: 73%.

The C = 3.0 configuration provided the best overall balance among the tested configurations.

**Model Limitation:**
- Neutral sentiment recall is 55%.
- Some neutral tweets are incorrectly classified as negative.
- Further improvements may be explored in future work.

### Phase 6: Model Evaluation
- Generated a classification report.
- Evaluated precision, recall, and F1-score.
- Generated a confusion matrix.
- Created a performance comparison graph.
- Tested the model using sample tweets.

### Phase 7: Application Development
- Developed a Streamlit interface.
- Added a tweet input field.
- Integrated the trained model.
- Added positive, negative, and neutral prediction results.

### Phase 8: GitHub Integration
- Initialized a Git repository.
- Added project files.
- Connected the local repository to GitHub.
- Uploaded the project to the remote repository.
- Added project documentation and evaluation graphs.

### Current Status
- Data preprocessing completed.
- Model training and evaluation completed.
- Final model selected and saved.
- Streamlit application developed.
- README and development documentation updated.
- Final GitHub synchronization pending.

## Important Note
Model accuracy and predictions are based on the Twitter US Airline Sentiment dataset and may not represent sentiment accurately in every real-world situation.
