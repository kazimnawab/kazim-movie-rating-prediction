# 🎬 Movie Rating Prediction Using Linear Regression

A Python-based supervised Machine Learning project that predicts movie ratings using the MovieLens 20M Dataset. The model uses Linear Regression to estimate the rating a specific user would assign to a movie they haven't seen yet, based on historical userId and movieId interaction patterns.

---

## 👨‍💻 Student Information

| Field | Details |
|-------|---------|
| Name | Kazim Nawab |
| Domain | Data Science |
| Department | Computer Science |
| Email | Kazimnawabgd@gmail.com |
| Contact | 03179542997 |
| Company | Arch Technologies |
| University | Khushal Khan Khattak University Karak (KKKUK) |

---

## 🛠️ Technologies Used

- Python 3.x
- pandas
- numpy
- scikit-learn (LinearRegression, train_test_split)
- sklearn.metrics (mean_absolute_error, mean_squared_error)

---

## 📁 Dataset

- **Source:** MovieLens 20M Dataset by GroupLens Research
- **Download:** https://grouplens.org/datasets/movielens/20m/
- **File Used:** `rating.csv`
- **Total Records:** 20 Million ratings

### Columns:
| Column | Description |
|--------|-------------|
| userId | Unique user identifier |
| movieId | Unique movie identifier |
| rating | Star rating (0.5 to 5.0) — TARGET |
| timestamp | Date and time of rating |

---

## ▶️ How to Run

**Step 1 — Install Libraries:**
```bash
pip install pandas numpy scikit-learn
```

**Step 2 — Download Dataset:**
```
https://grouplens.org/datasets/movielens/20m/
Place rating.csv at: C:\Users\PC\Desktop\arch intership\rating.csv
```

**Step 3 — Run Script:**
```bash
python Movie_Rating_Prediction.py
```

---

## 📊 Model Results

| Metric | Value |
|--------|-------|
| Mean Absolute Error (MAE) | 0.84 |
| Root Mean Squared Error (RMSE) | 1.05 |
| Predicted Rating (User 1, Movie 50) | 3.52 / 5.0 |

---

## 🔄 Project Workflow

1. Load `rating.csv` using pandas
2. Select `userId` and `movieId` as input features (X)
3. Select `rating` as target output (y)
4. Split data — 80% training / 20% testing
5. Train Linear Regression model
6. Predict on test data
7. Evaluate using MAE and RMSE
8. Predict rating for new user-movie pair

---

## 💡 Sample Prediction

```python
# Predict what User 1 would rate Movie 50
new_data = pd.DataFrame({'userId': [1], 'movieId': [50]})
predicted_rating = model.predict(new_data)
# Output: User 1 may rate Movie 50: 3.52
```

---

## 📝 Conclusion

Linear Regression model achieved MAE of 0.84 stars on 20M MovieLens records, successfully predicting personalized movie ratings for unseen user-movie combinations.
