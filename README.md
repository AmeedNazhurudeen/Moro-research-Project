# Moro-research-Project
# 🌿 MoRo Plant Phenotyping

## P20: Automated Plant-Scale Phenotyping from Robot-Acquired 3D Field Point Clouds

---

## 📌 Overview

**MoRo Plant Phenotyping** is a research-based computer vision project that focuses on extracting meaningful biological traits from **robot-acquired 3D field point clouds**.

The goal is to build a complete **automated pipeline** that converts raw 3D agricultural scan data into **interpretable plant and leaf-level traits** such as structure, geometry, and orientation.

This removes the need for manual measurement and enables scalable, high-throughput plant phenotyping.

---

## 🎯 Motivation

Understanding plant structure is essential for:

- 🌾 Crop breeding and genetic improvement  
- 🌱 Functional-structural plant modeling  
- 📊 Agricultural monitoring and yield prediction  
- 🤖 Robotics-driven smart farming  

### 🚧 Challenges in field data:
- Overlapping plants in dense environments  
- Occlusions and missing geometry  
- Noisy real-world 3D scans  
- Complex plant architecture  

This project addresses these challenges using **3D point cloud processing and structured geometric analysis**.

---

## 🚀 Project Objectives

The system aims to build an **end-to-end phenotyping pipeline** with the following components:

### 1. 🌱 Single Plant Separation
Segment individual plants from dense field point clouds despite overlap and noise.

### 2. 🌿 Leaf-Level Segmentation
Identify and separate individual leaves within each plant.

### 3. 🌳 Structural Representation
Generate skeleton-based representations of plant architecture for structural understanding.

### 4. 📏 Quantitative Trait Estimation
Compute biological traits such as:
- Leaf length  
- Leaf width  
- Leaf surface area  
- Leaf inclination  

---

## 🧠 End-to-End Pipeline



Raw 3D Point Cloud Data
↓
Preprocessing (Noise Removal, Filtering)
↓
Vegetation Segmentation
↓
Single Plant Segmentation
↓
Skeleton Extraction
↓
Leaf Instance Segmentation
↓
Trait Estimation
↓
Final Outputs & Visualization


---

## 🛰️ Dataset & Hardware

- 📡 Dataset: **MustC Field Plant Dataset**
- 🚜 Acquired using field robot platforms
- 📍 3D laser scanning in real agricultural environments
- 🌾 High-density point cloud data with real-world noise and occlusion

---

## 👨‍💻 Team Members

This project is developed by a team of 5:

- **Ameed Nazhurudeen**
- **Varun**
- **Fadly**
- **Abirami**
- **Denniston**

---

## ⚙️ Key Technical Components

### 🌱 Vegetation & Plant Segmentation
Separates vegetation from soil and isolates individual plants.

### 🌿 Leaf Instance Segmentation
Detects and separates individual leaves within each plant.

### 🌳 Skeleton Extraction
Generates structural representations of plant geometry.

### 📏 Trait Estimation
Computes measurable plant features for scientific analysis.

---

## 📈 Expected Outcome

A fully automated system that:

- Converts raw 3D field scans into structured plant models  
- Extracts reproducible biological traits  
- Supports scalable agricultural phenotyping  
- Enables research in plant modeling and robotics  

---

## 📚 Applications

- Agricultural robotics  
- Crop monitoring systems  
- Plant breeding research  
- Precision farming  
- Computational plant biology  

---

## 📌 Status

🚧 In Development — Academic Research Project (Point Cloud / Plant Phenotyping)

---

## 🤝 Contributions

This is a collaborative academic project developed as part of the Mobile robotics.

---

## ⭐ License

To be defined by the project team.

---

## 🙌 Acknowledgements

Special thanks to the course instructors and dataset providers for enabling this research project.
