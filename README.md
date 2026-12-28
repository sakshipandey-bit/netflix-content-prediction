# netflix-content-prediction
Machine Learning Classification System to Predict Netflix Content Types (Movie vs TV Show).

Your project URL: 
https://netflix-content-prediction.onrender.com

## About the Project

This project is part of my Artificial Intelligence Internship at **Auspify Technologies**.

While working with Netflix's content dataset, I wanted to explore how machine learning could identify the type of content using information such as its release year, rating, country, genre and director.

The idea was simple: build a model that learns from existing Netflix content and predicts whether a title belongs to the Movie or TV Show category.

I also wanted to make the project interactive, so I built a small web application where users can search for a title and see the model's prediction.

## What I Built

- A machine learning classification system for Netflix content.
- A title-search interface using Flask.
- A comparison of four different classification algorithms.
- A model evaluation system with performance metrics and visualisations.
- A saved trained model that can be reused by the web application.

## Machine Learning Models

I experimented with four algorithms to understand how differently they perform on the same dataset:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. K-Nearest Neighbors (KNN)

Instead of choosing an algorithm randomly, I compared their results using accuracy, precision, recall and F1-score.

## Dataset

I used the Netflix Titles dataset containing **8,790 records**.

| Content Type | Number of Titles |
|---|---:|
| Movies | 6,126 |
| TV Shows | 2,664 |
| Total | 8,790 |

The model uses five features:

- Release Year
- Rating
- Country
- Listed In (Genres)
- Director

The `duration` column was intentionally excluded because its format can reveal whether a record is a Movie or TV Show, potentially making the prediction misleading.

## Results

The model achieved an observed test accuracy of **98.75%**.

I also generated a confusion matrix and a model comparison chart to understand how well the algorithms classified both content categories.

The evaluation helped me see that accuracy alone doesn't tell the whole story, which is why I also considered precision, recall and F1-score.

## How the Application Works

1. Enter a Netflix title in the search box.
2. The application looks for the title in the dataset.
3. Its metadata is retrieved.
4. The trained machine learning model processes that information.
5. The predicted content type is displayed.

If a title isn't found, the application can suggest similar titles from the dataset.

*Note: The application searches the supplied dataset, not Netflix's live catalogue.*

## Tools & Technologies

- **Python** – Core programming
- **Pandas & NumPy** – Data handling
- **Scikit-learn** – Machine learning
- **Matplotlib & Seaborn** – Visualisation
- **Joblib** – Saving the trained model
- **Flask** – Web application
- **HTML & CSS** – User interface
- **Git & GitHub** – Version control

## Project Structure

```text
netflix-content-prediction/
│
├── main.py
├── app.py
├── netflix_titles.csv
├── requirements.txt
├── best_model.pkl
├── model_results.csv
├── confusion_matrix.png
├── model_comparison.png
├── README.md
│
├── templates/
│   └── index.html
│
└── static/
    ├── style.css
    └── script.js
```

## Run Locally

Clone the repository:

```bash
git clone https://github.com/sakshipandey-bit/netflix-content-prediction.git
cd netflix-content-prediction
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the models:

```bash
python main.py
```

Start the application:

```bash
python app.py
```

Open `http://127.0.0.1:5002` in your browser.

## What I Learned

This project gave me an opportunity to work through the complete machine learning workflow, from exploring a dataset and preparing features to training models, comparing their performance and integrating the selected model into a web application.

One of my biggest takeaways was understanding why preprocessing and feature selection matter just as much as choosing the algorithm.

It was a good opportunity to turn concepts I had been learning into something practical and interactive.

---

**Developed by Sakshi Kumari**

B.Tech CSE (AI & ML) | Artificial Intelligence Intern at Auspify Technologies

[GitHub Profile](https://github.com/sakshipandey-bit)
