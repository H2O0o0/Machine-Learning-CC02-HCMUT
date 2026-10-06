# **COURSE ASSIGNMENT: MACHINE LEARNING** Semester I - Academic Year 2026-2027 

Faculty of Computer Science and Engineering Ho Chi Minh City University of Technology, VNU-HCM 

## **1 Introduction** 

The Machine Learning course assignment aims to help students apply theoretical knowledge learned in class to solve real-world problems across various data types. By building data processing pipelines, extracting features, training models, and evaluating results, students will master the essential steps required to implement a complete machine learning system. 

The assignment content spans three popular data formats: tabular data, text data, and image data. Each data format has its own distinct characteristics, requiring students to select appropriate processing methods and models. Through this, students not only reinforce their theoretical understanding but also hone their practical implementation skills, analytical thinking, and scientific reporting capabilities. 

## **2 Overview of the Machine Learning Pipeline** 

In machine learning, a system is usually deployed as a sequence of steps known as a pipeline. A pipeline describes the entire process from raw data input to model training and evaluation. Currently, two common approaches are used: traditional machine learning pipelines and deep learning pipelines. 

A traditional machine learning pipeline typically includes: 

1. **EDA (Exploratory Data Analysis):** descriptive data statistics, visualization, missing value detection, outlier detection, and distribution analysis. 

2. **Data Preprocessing:** data cleaning, handling missing values, data normalization or standardization, categorical encoding, and train/test splitting. 

3. **Feature Extraction and Selection:** applying different techniques depending on the data type, for example: 

   - **Text Data:** 

      - Traditional: Bag-of-Words, TF-IDF, n-gram. 

      - Deep Learning: RNN/LSTM, Transformer (BERT, GPT). 

   - **Image Data:** 

1 

      - Traditional: HOG (Histogram of Oriented Gradients), SIFT, PCA for dimensionality reduction after image vectorization. 

      - Deep Learning: CNN (Convolutional Neural Network), ResNet, VGG, EfficientNet, Transformer-based models (ViT, Swin Transformer). 

   - **Tabular Data:** 

      - Traditional: statistical features (mean, std), normalization (z-score, minmax), categorical encoding (one-hot encoding, label encoding). 

      - Deep Learning: MLP (Multilayer Perceptron), TabNet, NODE (Neural Oblivious Decision Ensembles). 

4. **Model Training:** applying traditional machine learning algorithms such as Logistic Regression, SVM, k-NN, Random Forest, Naive Bayes. 

5. **Model Evaluation:** using metrics such as accuracy, precision, recall, and F1-score. 

A modern deep learning pipeline is typically simpler at the feature extraction stage due to the ability of neural networks to automatically learn representations: 

1. **EDA (Exploratory Data Analysis):** data visualization, descriptive statistics, distribution checking, and detecting missing or anomalous data. 

2. **Basic Data Preprocessing:** normalization, image resizing, text tokenization, and sequence padding. 

3. **Neural Feature Learning:** CNN for images, RNN/LSTM for sequential data, and Transformer for text and images (ViT, BERT). 

4. **End-to-End Training:** the entire model is optimized simultaneously using gradient descent. 

5. **Evaluation and Deployment:** using appropriate metrics (accuracy, F1-score, BLEU, IoU) and deploying the model into production applications. 

Within the scope of this course, students are required to implement the traditional pipeline approach. If a group additionally implements a deep learning pipeline and provides a comparison, bonus points will be awarded to encourage extension and creativity. 

## **3 Objectives** 

The assignment is designed with the following specific goals: 

- Understand and apply traditional machine learning pipelines, including data preprocessing, feature extraction, model training, and evaluation. 

- Develop programming skills to deploy machine learning models on different data types: tabular, text, and image. 

- Enhance skills in analyzing, comparing, and evaluating model performance using quantitative metrics. 

- Practice programming, experimentation, and scientific report writing. 

2 

- **Mandatory:** Implement a traditional machine learning pipeline on at least one data type. 

- **Encouraged:** Implement an additional deep learning pipeline to compare with the traditional pipeline. Groups with this extension will receive bonus points. 

## **4 Content** 

The course assignment covers three topics corresponding to three popular data types: tabular data, text data, and image data. Each group or individual must select at least one topic to implement. For each data type, students must complete all steps in the traditional machine learning pipeline, from EDA, preprocessing, feature extraction, model training, to evaluation. 

Performing EDA (Exploratory Data Analysis) is mandatory to ensure students thoroughly understand the characteristics of the data before performing analysis and building models. Additionally, if students implement an extra deep learning pipeline to compare with the traditional pipeline, bonus points will be added. This encourages students to expand their knowledge and gain a comprehensive view of both machine learning paradigms. 

### **4.1 Task 1: Machine Learning with Tabular Data** 

Students are divided into groups (see details in the Work Format section) and each group must select a suitable dataset to execute the assignment under the following constraints: 

- Groups must not select duplicate datasets. 

- The dataset must contain missing values so that students can practice imputation techniques. 

- The dataset must contain categorical values so that students can practice encoding techniques. 

- The sample size must be large enough to make the pipeline meaningful; specific dataset selections should be discussed directly with the instructor in class. 

Each group’s task is to construct a traditional machine learning pipeline for tabular data. The pipeline must be designed to allow configurable techniques and parameters at each step. For example: 

- **Scaling:** option to choose between `MinMaxScaler` and `StandardScaler` ; if `MinMaxScaler` is chosen, students should configure `feature` ~~`r`~~ `ange` . 

- **Dimensionality Reduction:** option to select PCA with different levels of preserved variance (e.g., 90%, 95%). 

- **Model:** option to select Logistic Regression, SVM, Random Forest, and compare results. 

The final output must include: an EDA report, pipeline description, tested hyperparameter configurations, and a performance comparison between configurations. 

3 

### **4.2 Task 2: Machine Learning with Text Data** 

Students are divided into groups (see details in the Work Format section) and each group must select a text dataset to execute the assignment under the following constraints: 

- Groups must not select duplicate datasets. 

- The dataset must exhibit content diversity (e.g., multiple topics or target classes). 

- The sample size must be large enough for the model to be meaningful; specific selections should be discussed directly with the instructor in class. 

In this task, students must implement at least two feature extraction approaches for text data: 

- **Traditional:** Bag-of-Words (BoW), TF-IDF, or n-gram. 

- **Modern (deep learning embeddings):** using deep learning models to represent text. Suggestions: 

   - Word2Vec or GloVe (pretrained embeddings). 

   - BERT, RoBERTa, or DistilBERT (Transformer-based contextual embeddings). 

Students need to run feature extraction and save the embedding results as `.npy` or `.h5` files, then use these embedding files as inputs for traditional classifiers or simple neural networks. 

The pipeline must be flexibly built, allowing configuration of preprocessing steps (stopword removal, tokenization, padding), choice of embedding techniques, and selection of classification models (Naive Bayes, Logistic Regression, SVM, or fine-tuning a BERT model). 

The final output must include: an EDA report (word count statistics, text length distribution, word frequencies), pipeline description, tested parameter configurations, and a performance comparison between traditional and modern approaches. 

### **4.3 Task 3: Machine Learning with Image Data** 

Students are divided into groups (see details in the Work Format section) and each group must select an image dataset under the following constraints: 

- Groups must not select duplicate datasets. 

- The dataset must have a sufficient number of images and diversity to make training meaningful; selection must be confirmed with the instructor. 

- Image dimensions and quality should be suitable for processing in practical environments (Google Colab or local machine). 

In this task, students must perform basic EDA on the image dataset (image dimensions, color channels, class distribution, number of samples per class), and then construct a pipeline following these steps: 

- **Modern Feature Extraction (deep learning features):** using pretrained deep learning models to extract image features. Suggestions: 

4 

- CNN: VGG16, ResNet, EfficientNet. 

- Transformer-based: Vision Transformer (ViT), Swin Transformer. 

These extracted features must be saved as `.npy` or `.h5` files to be used in downstream classification model training. 

The pipeline must allow flexibility in configuration (e.g., target resize dimensions, choice of pretrained feature extraction model, choice of classifier such as Logistic Regression, SVM, or Random Forest). 

The final output must include: an EDA report, pipeline description, saved feature representations, and a performance comparison among different deep learning feature models. 

## **5 Deliverables and Submission Requirements** 

The entire assignment implementation must use a Google Colab Notebook as its frontend. Students are encouraged to write supporting Python modules, then import and execute them directly inside Colab. 

The submitted Colab file must satisfy the following requirements: 

- Running `Runtime -> Run all` must execute the entire notebook successfully without any errors. 

- Must not rely on mounting personal cloud drives (Google Drive, Dropbox, etc.). 

- Data must be downloaded from a public link (provided directly in the notebook) and extracted directly into the Colab environment. 

- Data preparation steps and additional library installations (if any) must be clearly documented and run automatically within the notebook. 

In addition to the notebook, the submission package must include: 

- **PDF Report:** presenting EDA, pipeline design, conducted experiments, result comparisons, and analysis. 

- **Extracted Feature Files** (embeddings, feature vectors) saved in `.npy` or `.h5` format, attached with the submission or accessible via a clear download link. 

- **Clear Directory Structure** in the submission zip file ( `.zip` ), including: `notebooks/` , `modules/` , `reports/` , and `features/` folders. 

- Students are encouraged to publish the entire source code and documentation on GitHub and share the link inside the Colab notebook and report. Doing so earns bonus points as it demonstrates good software management and reproducible science practices. The GitHub repository’s `README` must contain complete information: 

   - Course name, course code, semester, academic year. 

   - Instructor information. 

   - Group member details: full name, student ID, email. 

5 

   - Assignment objectives. 

- Notebook execution guidelines (library requirements, data downloading instructions). 

   - Project folder structure. 

   - Link to PDF report and Colab notebook (if applicable). 

## **6 Group Work Format** 

Students must form groups of 2–3 members. Each group will complete all components of the course assignment (including extension tasks, if applicable) together. 

- **Group Registration:** Groups must register their group name and member details on the Google Sheet provided on the course LMS. 

- **Evidence Documentation:** During the project, groups are encouraged to maintain evidence files (photos, meeting videos, discussion minutes) to prove real collaboration. 

- **Work Distribution:** In the final report, each group must include a detailed task distribution table for every member, along with their percentage of contribution. Individual grades will be computed as: 

Individual Grade = Group Grade _×_ Contribution Percentage (%) 

## **7 Evaluation Criteria** 

The assignment will be graded based on the following criteria: 

- **Traditional Pipeline Completion (40%):** Fully covering EDA, preprocessing, feature extraction, model training, and evaluation. 

- **Quality of Analysis and Experiments (25%):** Comparing multiple configurations, explaining results, analyzing advantages and limitations. 

- **Report Quality (20%):** Clear structure, informative tables, visual figures, work distribution table, and individual contribution percentages. 

- **Completeness of Deliverables (10%):** Colab file runs successfully with `Run all` , clear directory structure, feature files saved in correct formats. 

- **Team Collaboration Spirit (5%):** Verification evidence of teamwork activities (photos/videos, meeting minutes). 

Additionally, students can earn bonus points: 

- **Deep Learning Pipeline:** +5% bonus if implemented to compare against the traditional pipeline. 

- **GitHub Repository Publication:** +5% bonus for well-organized repositories with a detailed `README` containing course info, instructor details, group members, execution guides, and report/Colab links. 

6 

_Note:_ Throughout the course, groups are required to submit periodic progress reports according to the schedule published by the instructor. This serves as the basis for assessing participation, progress, and workload distribution within each team. 

## **8 Deadline & Submission Method** 

- **Submission Method:** The assignment must be submitted through the designated Google Drive folder created and shared by the instructor. 

- **Deadline:** Specific submission deadlines are posted on the course LMS. 

7 

