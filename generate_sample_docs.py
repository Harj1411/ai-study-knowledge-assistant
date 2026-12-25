"""Generate three multi-page educational PDF course documents for the AI Study & Knowledge Assistant."""

from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer


OUTPUT_DIR = Path(__file__).parent / "sample_docs"


def build_styles():
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontSize=20,
        spaceAfter=14,
        leading=24,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=14,
        spaceBefore=12,
        spaceAfter=6,
        leading=18,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=15,
        spaceAfter=8,
    )
    bullet_style = ParagraphStyle(
        "BulletItem",
        parent=body_style,
        leftIndent=18,
        spaceAfter=5,
    )
    return title_style, heading_style, body_style, bullet_style


def add_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 9)
    canvas.drawString(0.75 * inch, 0.45 * inch, doc.title)
    canvas.drawRightString(letter[0] - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def write_pdf(filename: str, doc_title: str, pages: list[dict]):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / filename
    title_style, heading_style, body_style, bullet_style = build_styles()

    doc = SimpleDocTemplate(
        str(path),
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=doc_title,
    )
    story = []
    for idx, page in enumerate(pages):
        if idx == 0:
            story.append(Paragraph(doc_title, title_style))
            story.append(Spacer(1, 6))
        story.append(Paragraph(page["heading"], heading_style))
        for para in page["paragraphs"]:
            story.append(Paragraph(para, body_style))
        for bullet in page.get("bullets", []):
            story.append(Paragraph(f"&bull; {bullet}", bullet_style))
        if idx < len(pages) - 1:
            story.append(PageBreak())

    doc.build(story, onFirstPage=add_footer, onLaterPages=add_footer)
    return path


PYTHON_PAGES = [
    {
        "heading": "1. Python Fundamentals and Core Syntax",
        "paragraphs": [
            "Python is a high-level, interpreted programming language created by Guido van Rossum and first released in 1991. It emphasizes code readability through significant whitespace indentation rather than curly braces.",
            "Python uses dynamic typing, meaning variable types are determined at runtime rather than declared explicitly. Common primitive types include int for integers, float for floating-point numbers, str for Unicode text strings, and bool for Boolean values True and False.",
            "Control flow relies on if, elif, and else statements for branching, and for and while loops for iteration. Python supports list comprehensions such as [x * x for x in range(10)] to build collections concisely.",
        ],
        "bullets": [
            "Indentation uses four spaces per level according to the PEP 8 style guide.",
            "Type hints (PEP 484) allow optional static type checking with tools like mypy.",
            "The built-in len() function returns the number of items in a sequence or mapping.",
            "Python 3 uses UTF-8 as the default source encoding and treats print as a function.",
        ],
    },
    {
        "heading": "2. Built-in Data Structures",
        "paragraphs": [
            "Python provides four primary built-in collection types: lists, tuples, dictionaries, and sets. Choosing the right structure improves both clarity and algorithmic performance.",
            "A list is an ordered, mutable sequence written with square brackets, supporting indexing, slicing, append(), and pop(). A tuple is an ordered, immutable sequence written with parentheses, making it safe for fixed records and usable as dictionary keys when all elements are hashable.",
            "A dictionary maps unique hashable keys to values with average O(1) lookup time. Since Python 3.7, dictionaries preserve insertion order as a language guarantee. A set stores unique, unordered elements and provides O(1) average-case membership testing as well as mathematical union, intersection, and difference operations.",
        ],
        "bullets": [
            "List lookup by value takes O(n) time, whereas dictionary key lookup takes O(1) average time.",
            "Use tuples for heterogeneous fixed data such as coordinates (latitude, longitude).",
            "Sets automatically eliminate duplicate items when constructed from a list.",
            "Dictionary keys must be immutable types such as strings, numbers, or tuples of immutables.",
        ],
    },
    {
        "heading": "3. Functions, Modules, and Object-Oriented Programming",
        "paragraphs": [
            "Functions in Python are defined using the def keyword and may accept positional arguments, keyword arguments, default values, *args for variable positional arguments, and **kwargs for variable keyword arguments. Lambda expressions define small anonymous single-expression functions.",
            "Python supports object-oriented programming through classes defined with the class keyword. The __init__ method initializes a new instance, and self refers to the current object. Inheritance lets a subclass reuse and override methods from a parent class, enabling polymorphism.",
            "Code organization uses modules (individual .py files) and packages (directories containing modules and typically an __init__.py file). Virtual environments created with python -m venv isolate project dependencies so different projects do not conflict.",
        ],
        "bullets": [
            "Encapsulation bundles data and methods inside classes; a leading underscore signals internal use.",
            "Decorators wrap functions or methods to extend behavior without modifying their source code.",
            "The standard library includes pathlib, json, datetime, collections, and csv.",
            "Always avoid mutable default arguments like def add(item, target=[]); use None instead.",
        ],
    },
    {
        "heading": "4. Error Handling and File I/O",
        "paragraphs": [
            "Robust Python programs handle runtime errors using try, except, else, and finally blocks. Catching specific exceptions such as ValueError, FileNotFoundError, or KeyError is strongly preferred over a bare except clause because it avoids hiding unexpected bugs.",
            "File operations should always use a context manager via the with statement, such as with open('notes.txt', 'r', encoding='utf-8') as f. Context managers guarantee that files are properly closed even if an exception occurs while reading or writing.",
            "Python provides the json module for serializing and deserializing structured data between dictionaries or lists and JSON text. The csv module handles tabular text files safely, including fields containing commas or quotes.",
        ],
        "bullets": [
            "The finally block executes regardless of whether an exception was raised or caught.",
            "The else block after except runs only when the try block succeeds without raising an exception.",
            "Custom exceptions should inherit from the built-in Exception class.",
            "Specifying encoding='utf-8' prevents platform-dependent text decoding errors on Windows.",
        ],
    },
]

ML_PAGES = [
    {
        "heading": "1. Introduction to Machine Learning Paradigms",
        "paragraphs": [
            "Machine learning enables computer systems to learn patterns from data instead of relying solely on explicitly programmed rules. The three main paradigms are supervised learning, unsupervised learning, and reinforcement learning.",
            "In supervised learning, models are trained on labeled examples consisting of input features X and target outputs y. Classification predicts discrete categories such as spam versus not spam, while regression predicts continuous numeric values such as house prices.",
            "In unsupervised learning, data has no target labels. Common tasks include clustering (for example, k-means grouping similar customers) and dimensionality reduction (such as Principal Component Analysis, PCA, used for visualization and noise reduction). Reinforcement learning trains an agent to maximize cumulative reward through trial-and-error interaction with an environment.",
        ],
        "bullets": [
            "Supervised algorithms include linear regression, logistic regression, decision trees, and random forests.",
            "Unsupervised algorithms include k-means clustering, DBSCAN, and PCA.",
            "Feature scaling such as standardization is important for distance-based models and gradient descent.",
            "Splitting data into training, validation, and test sets prevents overly optimistic evaluation.",
        ],
    },
    {
        "heading": "2. Overfitting, Underfitting, and Regularization",
        "paragraphs": [
            "The fundamental goal of machine learning is generalization: performing accurately on unseen data rather than merely memorizing the training set. This tradeoff is explained through bias and variance.",
            "Underfitting happens when a model is too simple to capture the underlying structure of the data, causing high bias and poor performance on both training and test sets. Overfitting happens when a model is overly complex and memorizes noise in the training data, causing high variance: very low training error but high test error.",
            "Regularization reduces overfitting by adding a penalty term for model complexity to the loss function. L1 regularization (Lasso) penalizes the absolute value of weights and encourages sparse solutions by driving some weights to zero. L2 regularization (Ridge) penalizes the squared magnitude of weights, shrinking them smoothly toward zero.",
        ],
        "bullets": [
            "Cross-validation (commonly 5-fold or 10-fold) estimates generalization performance more reliably than a single split.",
            "Increasing the amount of representative training data helps reduce variance and overfitting.",
            "Early stopping halts neural network training when validation loss stops improving.",
            "Dropout randomly deactivates a fraction of neurons during training to prevent co-adaptation.",
        ],
    },
    {
        "heading": "3. Model Evaluation Metrics",
        "paragraphs": [
            "Selecting the right evaluation metric depends on the problem type and class balance. For classification, accuracy measures the fraction of all predictions that are correct, which can be misleading on highly imbalanced datasets.",
            "Precision measures how many predicted positive instances are actually positive: TP / (TP + FP). Recall measures how many actual positive instances the model successfully identifies: TP / (TP + FN). The F1 score is the harmonic mean of precision and recall: 2 * (Precision * Recall) / (Precision + Recall).",
            "For regression tasks, Mean Squared Error (MSE) averages squared prediction errors and penalizes large mistakes heavily. Root Mean Squared Error (RMSE) returns the error in the original target units. Mean Absolute Error (MAE) averages absolute errors and is less sensitive to outliers than MSE.",
        ],
        "bullets": [
            "A confusion matrix breaks classification results into TP, FP, TN, and FN counts.",
            "ROC-AUC evaluates a classifier's ability to rank positives above negatives across all thresholds.",
            "For medical screening where missing a disease is costly, high recall is prioritized.",
            "For spam filtering where blocking legitimate mail is costly, high precision is prioritized.",
        ],
    },
    {
        "heading": "4. Neural Networks and Gradient Descent",
        "paragraphs": [
            "An artificial neural network organizes neurons into an input layer, one or more hidden layers, and an output layer. Each neuron computes a weighted sum of its inputs plus a bias term, then applies a non-linear activation function such as ReLU (Rectified Linear Unit), sigmoid, or tanh.",
            "Training adjusts weights to minimize a loss function using gradient descent. At each step, the algorithm updates parameters in the opposite direction of the gradient scaled by the learning rate alpha. If the learning rate is too large, training can diverge; if it is too small, convergence becomes very slow.",
            "Backpropagation applies the chain rule of calculus from the output layer backward to compute gradients for every weight efficiently. Modern optimizers like Adam combine momentum with adaptive per-parameter learning rates for faster and more stable convergence.",
        ],
        "bullets": [
            "ReLU(x) = max(0, x) helps mitigate the vanishing gradient problem in deep networks.",
            "Batch gradient descent uses the whole dataset per update; stochastic gradient descent uses one sample.",
            "Mini-batch gradient descent balances gradient stability and hardware efficiency.",
            "Softmax converts raw output logits into a probability distribution for multi-class classification.",
        ],
    },
]

DB_PAGES = [
    {
        "heading": "1. Relational Model and Keys",
        "paragraphs": [
            "A relational database organizes data into tables (relations) consisting of rows (tuples) and columns (attributes). Each table represents an entity type such as Students, Courses, or Enrollments, and every column has a defined data type.",
            "A primary key uniquely identifies each row in a table and cannot contain NULL values. A composite primary key combines two or more columns when no single column is unique on its own. A foreign key is a column in one table that references the primary key of another table to enforce referential integrity.",
            "Constraints maintain data quality directly in the database engine. Common constraints include NOT NULL (disallows missing values), UNIQUE (prevents duplicate values), CHECK (validates a Boolean condition), and DEFAULT (assigns a fallback value when none is supplied).",
        ],
        "bullets": [
            "Entity integrity requires every primary key value to be unique and non-null.",
            "Referential integrity ensures foreign key values match an existing parent row or are NULL.",
            "One-to-many relationships place the foreign key on the 'many' side table.",
            "Many-to-many relationships require a junction (bridge) table holding two foreign keys.",
        ],
    },
    {
        "heading": "2. SQL Queries, Filtering, and Joins",
        "paragraphs": [
            "Structured Query Language (SQL) is the standard language for querying and modifying relational databases. A SELECT query retrieves data using clauses evaluated logically in the order FROM, WHERE, GROUP BY, HAVING, SELECT, and ORDER BY.",
            "The WHERE clause filters individual rows before aggregation, whereas the HAVING clause filters grouped summary rows produced by GROUP BY. Aggregate functions such as COUNT(), SUM(), AVG(), MIN(), and MAX() summarize sets of rows into single values.",
            "Joins combine rows from multiple tables based on a related column. INNER JOIN returns only matching rows from both tables. LEFT JOIN returns all rows from the left table plus matching rows from the right table (using NULL where no match exists). FULL OUTER JOIN returns all rows from both tables, matching them where possible.",
        ],
        "bullets": [
            "Indexes speed up read queries on frequently filtered or joined columns but slow down writes slightly.",
            "Use parameterized queries instead of string concatenation to prevent SQL injection attacks.",
            "DISTINCT removes duplicate rows from the query result set.",
            "LIMIT (or TOP in SQL Server) restricts the number of rows returned by a query.",
        ],
    },
    {
        "heading": "3. Database Normalization (1NF to 3NF)",
        "paragraphs": [
            "Normalization is the systematic process of structuring relational tables to reduce data redundancy and prevent update, insertion, and deletion anomalies. The most commonly applied normal forms in practice are First Normal Form (1NF), Second Normal Form (2NF), and Third Normal Form (3NF).",
            "A table is in First Normal Form (1NF) when every column holds only atomic (indivisible) values and there are no repeating groups or comma-separated lists stored in a single cell. Second Normal Form (2NF) requires 1NF and removes partial dependencies, meaning every non-key attribute must depend on the entire primary key (especially relevant for composite keys).",
            "Third Normal Form (3NF) requires 2NF and eliminates transitive dependencies, meaning no non-key attribute should depend on another non-key attribute. Every non-key column must depend solely on the key, the whole key, and nothing but the key.",
        ],
        "bullets": [
            "Update anomaly: changing a value in one row leaves inconsistent duplicates elsewhere.",
            "Insertion anomaly: inability to store a new entity without unrelated dummy data.",
            "Deletion anomaly: deleting a row accidentally removes unrelated valuable facts.",
            "Denormalization is sometimes applied intentionally in analytics warehouses to improve read speed.",
        ],
    },
    {
        "heading": "4. Transactions and ACID Properties",
        "paragraphs": [
            "A database transaction groups one or more SQL statements into a single logical unit of work, such as debiting one bank account and crediting another. Transactions guarantee reliable state transitions even when errors or concurrent users occur.",
            "Reliable databases satisfy the four ACID properties: Atomicity, Consistency, Isolation, and Durability. Atomicity ensures all-or-nothing execution: if any statement fails, the entire transaction is rolled back. Consistency guarantees that every completed transaction moves the database from one valid state satisfying all constraints to another valid state.",
            "Isolation ensures that concurrent transactions do not interfere with one another in unsafe ways, controlled via isolation levels such as Read Committed, Repeatable Read, and Serializable. Durability guarantees that once a transaction is committed, its changes survive power loss or system crashes, typically through write-ahead logging (WAL).",
        ],
        "bullets": [
            "COMMIT permanently saves all changes made within the current transaction.",
            "ROLLBACK undoes all uncommitted changes if an error occurs.",
            "Write-ahead logging records changes to durable storage before acknowledging a commit.",
            "Higher isolation levels prevent anomalies like dirty reads and phantom reads but can reduce concurrency.",
        ],
    },
]


def main():
    paths = [
        write_pdf("01_python_programming_notes.pdf", "Python Programming Course Notes", PYTHON_PAGES),
        write_pdf("02_machine_learning_fundamentals.pdf", "Machine Learning Fundamentals Notes", ML_PAGES),
        write_pdf("03_database_systems_and_sql.pdf", "Database Systems and SQL Notes", DB_PAGES),
    ]
    for p in paths:
        print(f"Created: {p}")


if __name__ == "__main__":
    main()
