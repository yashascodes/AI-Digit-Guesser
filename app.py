import streamlit as st
from sklearn.datasets import load_digits
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

st.title("Machine Learning Behind the Scenes")
depth = st.sidebar.slider("Depth", 1, 20, 5)  

digits = load_digits()
X = digits.data
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

train_s = []
test_s = []
models = []

depths = list(range(1, 21))

for i in depths:
  tree = DecisionTreeClassifier(max_depth=i, random_state = 42)
  tree.fit(X_train, y_train)
  train_score = tree.score(X_train, y_train)
  test_score = tree.score(X_test, y_test)
  train_s.append(train_score)
  test_s.append(test_score)
  models.append(tree)


st.metric("Train accuracy", f"{train_s[depth - 1]:.1%}")
st.metric("Test accuracy", f"{test_s[depth - 1]:.1%}")

train_p = train_s[depth - 1]
test_p = test_s[depth - 1]
gap = train_p - test_p

if gap > 0.12:
  st.warning("Overfitting!")
elif test_p < max(test_s) - 0.1:
  st.info("Underfitting.")
else:
  st.success("This is optimal depth.")

fig, ax = plt.subplots()
ax.axvline(depth, color='red', linestyle='--')
ax.plot(depths, train_s, label="train")
ax.plot(depths, test_s, label="test")
ax.set_title("Train and Test Graph")
ax.set_xlabel('Depth')
ax.set_ylabel('Accuracy')
ax.legend()
st.pyplot(fig)

idx = st.slider("Image Indexes", 0, len(X_test) - 1)
grid = X_test[idx].reshape(8, 8)
fig2, ax2 = plt.subplots()
prediction = models[depth - 1].predict([X_test[idx]])[0]
ax2.imshow(grid)
ax2.axis('off')
st.pyplot(fig2)

if prediction == y_test[idx]:
  st.success(f"The model guessed {prediction}, and the digit was {y_test[idx]}")
else:
  st.error(f"The model guessed {prediction}, but the digit was {y_test[idx]}")

with st.expander("What is underfitting?"):
  st.write("Underfitting is a case in machine learning that happens when a model is too simple and never actually finds patterns in the data it is given. When this occurs, a model scores poorly on both training and testing data, making it a very bad choice to actually deploy for usage.")
with st.expander("What is overfitting?"):
  st.write("Overfitting is a case in machine learning where a model memorizes the training data and doesn't learn the pattern in the data. This can be seen on the graph: when the train (blue) line is at 100%, the test (orange) line is a little bit lower than 85%.")
with st.expander("What is training data?"):
  st.write()
with st.expander("What is testing data?"):
  st.write()
with st.expander("What is depth?"):
  st.write()
with st.expander("What are the other practical uses of AI/ML?"):
  st.write()
