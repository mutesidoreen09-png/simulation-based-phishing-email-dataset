

# Data Collection Methodology

## 1. Data Collection Approach

This study adopted a secondary data collection approach using an existing publicly available email dataset as the primary source of real email messages. Secondary data collection was selected because the research focused on developing a simulation-based framework for generating synthetic phishing emails rather than collecting new phishing messages from email users or conducting live phishing activities.

The study used the Nazario phishing email corpus, which contains examples of phishing and legitimate email messages. The dataset provided the textual content required to train the generative model and evaluate the performance of email classification algorithms. In addition to the original dataset, synthetic phishing email messages were generated using a conditional Sequence Generative Adversarial Network (SeqGAN) developed as part of this research.

## 2. Source of the Original Dataset

The primary dataset used in the study was the Nazario phishing email corpus. It contained 5,809 email records, comprising 1,718 phishing emails and 4,091 legitimate emails. Each record contained an email body and a corresponding class label identifying the email category.

The dataset was selected because it provided both phishing and legitimate email examples, making it suitable for investigating class imbalance and developing email classification models. The original class distribution was also useful for establishing a baseline for constructing datasets with different phishing proportions.

The class labels were represented as follows:

- **Phishing emails:** Labelled as 1.
- **Legitimate emails:** Labelled as 0.

The study focused primarily on the email body because the research investigated textual characteristics that could be learned and reproduced by a sequence-based generative model.

## 3. Data Acquisition and Preparation

The original email dataset was obtained in CSV format and loaded into the Python development environment for processing. The relevant fields, particularly the email body and class label, were selected for the study.

An initial examination was conducted to understand the dataset structure, class distribution, and completeness of the email content. The email records were prepared for subsequent processing by examining missing or empty messages, duplicate records, and inconsistencies in the textual content.

Text preprocessing was applied to prepare the email messages for machine learning and sequence-based generation. The preparation process included normalising text, handling unnecessary formatting, and converting email content into a consistent representation. The original class labels were retained to distinguish phishing emails from legitimate messages.