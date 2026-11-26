# House Clustering Using K-Means

## Problem Statement
To group similar housing areas in California based on median income and geographical location using the K-Means Clustering algorithm.

## Project Overview

This project uses an unsupervised machine learning algorithm,
**K-Means**, to discover groups of similar housing areas in California.

The model uses three features:

-   `MedInc` --- median income
-   `Latitude` --- geographical latitude
-   `Longitude` --- geographical longitude

The dataset contains information about California census block groups.
**Each row represents a geographical area, not an individual house.**

The `MedHouseVal` feature is not used to train the clustering model. It
is examined after clustering to help interpret and compare the resulting
groups.

## Objectives

-   Explore and understand the California Housing dataset.
-   Perform exploratory data analysis (EDA).
-   Select suitable features for clustering.
-   Scale features before applying a distance-based algorithm.
-   Train a K-Means clustering model.
-   Use the Elbow Method and Silhouette Score to compare cluster counts.
-   Visualize the clusters and their centroids.
-   Interpret the clusters using summary statistics.

## Dataset

The project uses `housing.csv`, containing **20,640 rows and 9 numerical
columns**.

  -----------------------------------------------------------------------
  Column                              Description
  ----------------------------------- -----------------------------------
  `MedInc`                            Median income of households in the
                                      area, in tens of thousands of
                                      dollars

  `HouseAge`                          Median house age in the area

  `AveRooms`                          Average number of rooms per
                                      household

  `AveBedrms`                         Average number of bedrooms per
                                      household

  `Population`                        Population of the area

  `AveOccup`                          Average household occupancy

  `Latitude`                          Geographical latitude

  `Longitude`                         Geographical longitude

  `MedHouseVal`                       Median house value, in units of
                                      \$100,000
  -----------------------------------------------------------------------

Initial inspection found no missing values.

> **Dataset note:** The observations represent census block groups, not
> individual houses. Therefore, this project clusters housing areas.

## Technologies and Libraries

-   Python
-   Jupyter Notebook
-   Pandas
-   NumPy
-   Matplotlib
-   Seaborn
-   Scikit-learn

## Project Workflow

1.  **Data loading:** Load the CSV dataset using Pandas.
2.  **Data inspection:** Check dimensions, data types, descriptive
    statistics, missing values, and duplicate rows.
3.  **Exploratory Data Analysis:** Use histograms, boxplots, and a
    correlation heatmap to understand the data.
4.  **Feature selection:** Select `MedInc`, `Latitude`, and `Longitude`
    as clustering inputs.
5.  **Feature scaling:** Apply `StandardScaler` so features with larger
    numerical scales do not dominate distance calculations.
6.  **Model selection:** Compare candidate values of K using the Elbow
    Method and Silhouette Score.
7.  **Model training:** Train the final K-Means model with three
    clusters.
8.  **Cluster interpretation:** Examine cluster sizes, centroids, and
    average feature values.
9.  **Visualization:** Plot geographical clusters and their centroids.

## Choosing the Number of Clusters

Two methods were used to help choose the number of clusters.

### 1. Elbow Method

The Elbow Method compares model inertia for different values of K.
Inertia is the sum of squared distances between observations and their
assigned cluster centroids. It generally decreases as K increases.

### 2. Silhouette Score

The Silhouette Score measures how well observations fit within their
assigned clusters compared with the nearest alternative cluster. Its
value ranges from **-1 to +1**; a higher value generally indicates
better-defined clusters.

The following sampled scores were obtained using a sample of 3,000
observations:

    Number of clusters (K)   Sampled Silhouette Score
  ------------------------ --------------------------
                         2                     0.5525
                         3                     0.5287
                         4                     0.4444

K = 2 had the highest sampled Silhouette Score among these three tested
values. However, **K = 3 was selected for the final project model** as a
practical choice considering the Elbow Method and the usefulness of
interpreting three groups. This does not mean K = 3 is mathematically
optimal for every possible evaluation criterion.

## Final Model

The final model configuration:

-   Algorithm: `KMeans`
-   Number of clusters: `3`
-   `random_state`: `42`
-   `n_init`: `10`
-   Input features: scaled `MedInc`, `Latitude`, and `Longitude`

Example:

``` python
from sklearn.cluster import KMeans

final_kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

final_labels = final_kmeans.fit_predict(X_scaled)
df["Cluster"] = final_labels
```

## Results and Visualizations

The notebook includes:

-   Feature distribution histograms
-   Boxplots for potential outlier inspection
-   Correlation heatmap
-   Elbow Method plot
-   Silhouette Score comparison
-   Geographical scatter plot coloured by cluster
-   Cluster centroid visualization
-   Cluster count and percentage summaries
-   Cluster-wise descriptive statistics



## Key Learnings

Through this project, I learned:

-   The difference between supervised and unsupervised learning.
-   How the K-Means clustering algorithm works.
-   Why feature scaling is important for distance-based algorithms.
-   How to use the Elbow Method and Silhouette Score.
-   How to visualize and interpret clusters.
-   Why model evaluation should consider more than one metric.

## Limitations and Future Improvements

-   K-Means works best for clusters with relatively compact shapes and
    may not capture every geographical pattern.
-   Results depend on feature selection, scaling, and the chosen number
    of clusters.
-   The Silhouette Scores reported here are sampled estimates.
-   The dataset describes census block groups rather than individual
    properties.
-   Future work could compare K-Means with DBSCAN or hierarchical
    clustering and explore additional geographical visualizations.

# Conclusion

In this project, we applied the **K-Means Clustering algorithm** to the California Housing dataset to group geographical areas based on their median income and geographical location (latitude and longitude).

The project involved data exploration, feature selection, data preprocessing, feature scaling, and applying the K-Means algorithm.

We used the Elbow Method and Silhouette Score to help select the number of clusters. After comparing the results, we selected **K = 3** for our final model.

The model divided the dataset into three clusters. We then analyzed their characteristics using average income, median house value, house age, and population.

The visualizations helped us understand the geographical distribution of the clusters and the differences between them.

**Key learning outcomes:**
- Understanding unsupervised machine learning.
- Learning how K-Means clustering works.
- Understanding the importance of feature scaling.
- Using the Elbow Method and Silhouette Score.
- Visualizing and interpreting clusters.

Overall, this project demonstrates how K-Means can be used to discover patterns and group similar geographical housing areas without predefined labels.

## References

-   [Kaggle: Clustering with K-Means --- Ryan
    Holbrook](https://www.kaggle.com/code/ryanholbrook/clustering-with-k-means)
-   [Scikit-learn:
    KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
-   [Scikit-learn:
    StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
-   [Scikit-learn: Silhouette
    Score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)

------------------------------------------------------------------------

**Project:** House Clustering Using K-Means\
**Type:** Machine Learning / Unsupervised Learning\
**Author:** \[Deepnandan Kumar \]
