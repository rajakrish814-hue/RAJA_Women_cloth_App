#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Data Handling

import pandas as pd
import numpy as np

# Data Visualization

import seaborn as sns 
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')  

#Data Machine Learning - Preprocessing

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder,OneHotEncoder,StandardScaler,MinMaxScaler
from sklearn.impute import SimpleImputer

# Machine Learning Models

from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.tree import DecisionTreeRegressor,DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier

# Model Evaluation

from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score


# In[2]:


import pandas as pd
df=pd.read_csv(r"C:\Users\rajak\OneDrive\Desktop\AIML COACHING\women_Clothing project .csv")
df


# In[3]:


df.head()



# In[4]:


df.tail()


# In[5]:


df.info()


# In[6]:


df.columns


# In[7]:


df.isnull().sum()


# In[8]:


df.dtypes


# In[9]:


df.shape


# In[10]:


shape=df.shape
#print("Number Of Rows :", shape[0])
#print("Number Of Columns :",shape[1])


# In[11]:


df.describe()


# In[12]:


null_count = df.isnull().sum()
null_percent = (df.isnull().sum() / len(df)) * 100

null_df = pd.DataFrame({
    'Null Count': null_count,
    'Null %': null_percent
})

print(null_df)


# In[13]:


#GroupbBy
df.groupby('category').agg({
    'price_usd':'mean',
    'units_sold':'sum',
    'return_rate':'mean',
    'rating': 'mean'
})


# In[14]:


df.groupby("category").size()


# In[15]:


df.columns


# In[16]:


df_cont=df[[
    'price_usd',
    'discount_percent',
    'rating',
    'review_count',
    'stock_quantity',
    'units_sold',
    'return_rate']]


# In[17]:


# Statistical Analysis


# In[18]:


Analysis_list=[]
for col in df_cont.columns:
    data=df[col]
    Analysis_list.append({
        'Feature':col,
        'Min':data.min,
        '25%':data.quantile(0.25),
        'Mean':data.mean(),
        'Median-50%':data.median(),
        '75%':data.quantile(0.75),
        'Max':data.max(),
        'std':data.std(),
        'var':data.var(),
        'Total_Values':data.count(),
        'Any Zero':(data==0).any(),
        'Any Positive?':(data>0).any(),
        'Any Negitive':(data<0).any(),
        'Skew':round(data.skew(),3),
        'Kurtosis':round(data.kurtosis(),3)


    })

analysis_summary=pd.DataFrame(Analysis_list)
pd.set_option('display.max_columns',None)
print(analysis_summary)


# In[19]:


# Ploting Graph



# In[20]:


import seaborn as sns
import matplotlib.pyplot as plt
sns.kdeplot(data=df_cont,x="units_sold")
plt.show()


# In[21]:


# Set the Plot Style
sns.set(style='darkgrid')
# creat subplots:1 row, 5 columns
fig,axes = plt.subplots(1,5,figsize=(30,15))

#KDE plot
sns.kdeplot(data=df_cont,x='units_sold',ax=axes[0])
axes[0].set_title("KDE PLOT")
#Histogram Plot
sns.histplot(data=df_cont,x='units_sold',ax=axes[1])
axes[1].set_title("HISTOGRAM PLOT")

# Hist+KDE Altanative of Displot
sns.histplot(data=df_cont,x='units_sold',ax=axes[2])
axes[2].set_title("Hist+KDE")
#Rugplot
sns.rugplot(data=df_cont,x='units_sold',ax=axes[3])
axes[3].set_title("Rug Plot")
#ECDF
sns.ecdfplot(data=df_cont,x='units_sold',ax=axes[4])
axes[4].set_title("ECDF Plot")

plt.tight_layout()
plt.show()


# In[22]:


# Ploting on Multiple Columns


# In[23]:


# Set Style 
sns.set(style="whitegrid")

# list of columns to plot 

columns=df_cont.columns

# Define ploat Functions and titles

plot_funcs=[
    lambda data,ax,col:sns.kdeplot(data=data,x=col,ax=ax),
    lambda data,ax,col:sns.histplot(data=data,x=col,ax=ax),
    lambda data,ax,col:sns.histplot(data=data,x=col,kde=True,ax=ax),
    lambda data,ax,col:sns.rugplot(data=data,x=col,ax=ax),
    lambda data,ax,col:sns.ecdfplot(data=data,x=col,ax=ax)
]
plot_titles=['KDE Plot','Histogram','Distplot(Hist+KDE)','Rugplot','ECDF Plot']

# Loop through each columns
for col in columns:
    fig,axes =plt.subplots(1,5,figsize=(20,4))
    for ax,func,title in zip(axes,plot_funcs,plot_titles):
        func(df_cont,ax,col)
        ax.set_title(f"{title}-{col}")
    plt.tight_layout()
    plt.show()


# In[24]:


# Distribution of Categorical Data


# In[25]:


# set the plot style
sns.set(style="whitegrid")
# Create The count plot
plt.figure(figsize=(20,10))
ax=sns.countplot(data=df,x="category")

# Add labels on top bars
for p in ax.patches:
    height=p.get_height()
    ax.annotate(f'{height}',
                (p.get_x()+p.get_width()/2.,height),
                ha='center',va="bottom",fontsize=22)
plt.title("count of each category")
plt.xlabel('category')
plt.ylabel('count')
plt.tight_layout()
plt.show()



# In[26]:


# Outliers


# In[27]:


df.columns


# In[28]:


fig=plt.figure(figsize=(10,6))
sns.relplot(data=df,x='season',y='units_sold')
plt.title("Season wise Units_Sold")
plt.tight_layout()
plt.show()


# In[29]:


fig=plt.figure(figsize=(20,10))
sns.histplot(data=df,x='price_usd',kde=True)
plt.title(' Distribution of Product Prices ')
plt.show()


# In[30]:


fig=plt.figure(figsize=(10,6))
sns.scatterplot(data=df,x='price_usd',y='units_sold',hue='category',alpha=0.7)
plt.title('price_usd,product sales Relationship')



plt.show()


# In[31]:


fig=plt.figure(figsize=(10,6))
sns.boxplot(data=df,x='season',y='return_rate')
plt.title("Rating on subcategory")
plt.show()


# In[32]:


fig=plt.figure(figsize=(10,6))
sns.boxenplot(data=df,x='units_sold')
plt.title("Units_sold in the womens colthing")
plt.show()


# In[33]:


df.columns


# In[34]:


fig=plt.figure(figsize=(20,11))
sns.scatterplot(data=df,x='review_count',y='units_sold',hue='category',size='price_usd')
plt.tight_layout()
plt.title("Most Units_Sold Colths relationship between price_usd")
plt.show()


# In[35]:


fig=plt.figure(figsize=(10,6))
sns.scatterplot(data=df,x="style",y="rating")
plt.show()


# In[36]:


fig=plt.figure(figsize=(10,6))
sns.scatterplot(data=df,x='material',y='units_sold')
plt.show()


# In[37]:


# Feature Selection


# In[38]:


fig = plt.figure(figsize=(10,6))
corr = df.select_dtypes(include='number').corr()
sns.heatmap(corr, annot=True)#, cmap='coolwarm')#, fmt='.2f', linewidths=0.5)
plt.title('Correlation Heatmap of Product Pricing, Demand, Inventory, Reviews, and Returns')
plt.show()


# In[39]:


df.columns


# In[40]:


df.drop(["product_id"],axis=1,inplace=True)
df.head()


# In[41]:


# Select Feature And Target


# In[42]:


import pandas as pd


# In[43]:


df.columns


# In[44]:


X=df[['category', 'subcategory', 'material', 'color', 'size', 'season',
       'style', 'price_usd', 'discount_percent', 'rating', 'review_count',
       'stock_quantity', 'return_rate']]
y=df['units_sold']
print("selected Features and Traget variables")


# In[45]:


#Train_Test split
from sklearn.model_selection import train_test_split


# In[46]:


X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42

)


# In[47]:


cat_cols=X.select_dtypes(include=['object']).columns


# In[48]:


# Create DataPreprocessing
from sklearn.preprocessing import LabelEncoder,OneHotEncoder,StandardScaler,MinMaxScaler


# In[49]:


print(X_train.columns.tolist())


# In[50]:


print(X_train.head())


# In[51]:


print(cat_cols)


# In[52]:


print(X_train.columns)


# In[53]:


# one-Hot Encoding
X_train=pd.get_dummies(
    X_train,

    columns=cat_cols,
    drop_first=True
)
X_test=pd.get_dummies(
    X_test,
    columns=cat_cols,
    drop_first=True
)
X_test=X_test.reindex(columns=X_train.columns,
fill_value=0)


# In[54]:


from sklearn.tree import DecisionTreeRegressor,DecisionTreeClassifier


# In[55]:


model_load = DecisionTreeRegressor(
    max_depth=5,
    min_samples_leaf=5,
    random_state=42
)

model_load.fit(X_train, y_train)


# In[56]:


y_pred=model_load.predict(X_test)


# In[57]:


dt=pd.DataFrame({'Actual value':y_test,'predict value':y_pred})
dt.head()


# In[58]:


# Predicted VS ActualPlot


# In[59]:


plt.scatter(y_test,y_pred,color='red')
plt.xlabel('Actual Units_sold')
plt.ylabel('Predict Values')
plt.title("Actual vs Predicted Sales (DT)")
plt.show()


# In[60]:


residuals=y_test-y_pred
plt.scatter(y_pred,residuals)
plt.axhline(0,color='red')
plt.xlabel("Predicted units_sold")
plt.ylabel("Residuals")
plt.title("Residual plot(DT)")
plt.show()


# In[61]:


# Evaluate Metrics


# In[62]:


import numpy as np
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score


# In[63]:


mae=mean_absolute_error(y_test,y_pred)
mse=mean_squared_error(y_test,y_pred)
rmse=np.sqrt(mse)
print("mean_absolute_error:",mae)
print("mean_squared_error :",mse)
print("RMSE :",rmse)


# In[64]:


r2=r2_score(y_test,y_pred)
print("R2 :",r2)


# In[65]:


import pickle
pickle.dump(model_load,open("raja_krishna ML_project.save","wb"))
print("======Model Saved raja krishna What Next======")


# In[66]:


# Load The Model


# In[67]:


model_load =pickle.load(open("raja_krishna ML_project.save",'rb'))
print("Raja krishna Model Loaded Next You  Do New Prediction")


# In[68]:


df.columns


# In[69]:


# New Prediction


# In[70]:


df["category"].unique()


# In[71]:


df["size"].unique()


# In[72]:


import pandas as pd
df=pd.read_csv(r"C:\Users\rajak\OneDrive\Desktop\AIML COACHING\women_Clothing project .csv")


# In[73]:


#df.head()


# import pandas as pd
#category=['Jeans', 'Dresses', 'T-Shirts', 'Sweaters', 'Blouses', 'Jumpsuits',
       #'Cardigans', 'Trousers', 'Skirts', 'Sets', 'Tops', 'Coats',
       #'Jackets', 'Loungewear', 'Activewear']
#cate=int(input("Select Category:"))
#category=category[cate-1]

#print(size)
#S=int(input("Select Size :"))
#size=size[S-1]
def menu(columns):
    values=df[columns].dropna().unique()
    print("/Select",columns)
    for i ,val in enumerate(values,1):
        print(i,".",val)
    choice=int(input("Entre Number to select the choice"))
    return values[choice-1]

category=menu("category")
subcategory=menu("subcategory")
material=menu("material")
color=menu("color")
size=menu("size")
season=menu("season")
style=menu("style")


price_usd=float(input("Enter Price_usd  :"))
discount_percent=float(input("Enter Discount_Percent:"))
rating=float(input("Enter Rating  :"))
review_count=int(input("Entre Reveiw_Count :"))
stock_quantity=int(input("Stock Quantity:"))
return_rate=float(input("Enter Your Returning :"))

X_val = pd.DataFrame({
    "category": [category],
    "subcategory": [subcategory],
    "material": [material],
    "color": [color],
    "size": [size],
    "season": [season],
    "style": [style],
    "price_usd": [price_usd],
    "discount_percent": [discount_percent],
    "rating": [rating],
    "review_count": [review_count],
    "stock_quantity": [stock_quantity],
    "return_rate": [return_rate]
})
# ADD THESE LINES
X_val = pd.get_dummies(
    X_val,
    columns=['category', 'size'],
    drop_first=True
)


X_val = X_val.reindex(
    columns=model_load.feature_names_in_,
    fill_value=0
)
y_test_pred=model_load.predict(X_val)
print("model_load Prediction For Womens clothing Units_Sold:",round(y_test_pred[0],2))

# In[ ]:


import streamlit as st
import pandas as pd
import pickle

# --------------------------
# Load Dataset
# --------------------------

df = pd.read_csv(r"C:\Users\rajak\OneDrive\Desktop\AIML COACHING\women_Clothing project .csv")

# --------------------------
# Load Trained Model
# --------------------------

model_load = pickle.load(
    open("raja_krishna ML_project.save", "rb")
)

# --------------------------
# Title
# --------------------------

st.title("👗 Womens Clothing Units Sold Prediction")

st.write(
    "Enter Product Details To Predict Units Sold"
)

# --------------------------
# Dropdown Options
# --------------------------

category = st.selectbox(
    "Select Category",
    sorted(df["category"].dropna().unique())
)

subcategory = st.selectbox(
    "Select SubCategory",
    sorted(df["subcategory"].dropna().unique())
)

material = st.selectbox(
    "Select Material",
    sorted(df["material"].dropna().unique())
)

color = st.selectbox(
    "Select Color",
    sorted(df["color"].dropna().unique())
)

size = st.selectbox(
    "Select Size",
    sorted(df["size"].dropna().unique())
)

season = st.selectbox(
    "Select Season",
    sorted(df["season"].dropna().unique())
)

style = st.selectbox(
    "Select Style",
    sorted(df["style"].dropna().unique())
)

# --------------------------
# Numerical Inputs
# --------------------------

price_usd = st.number_input(
    "Price USD",
    min_value=0.0
)

discount_percent = st.number_input(
    "Discount Percent",
    min_value=0.0
)

rating = st.number_input(
    "Rating",
    min_value=0.0,
    max_value=5.0
)

review_count = st.number_input(
    "Review Count",
    min_value=0,
    step=1
)

stock_quantity = st.number_input(
    "Stock Quantity",
    min_value=0,
    step=1
)

return_rate = st.number_input(
    "Return Rate",
    min_value=0.0
)

# --------------------------
# Prediction Button
# --------------------------

if st.button("Predict Units Sold"):

    X_val = pd.DataFrame({
        "category": [category],
        "subcategory": [subcategory],
        "material": [material],
        "color": [color],
        "size": [size],
        "season": [season],
        "style": [style],
        "price_usd": [price_usd],
        "discount_percent": [discount_percent],
        "rating": [rating],
        "review_count": [review_count],
        "stock_quantity": [stock_quantity],
        "return_rate": [return_rate]
    })

    # One Hot Encoding

    X_val = pd.get_dummies(
        X_val,
        columns=["category", "size"],
        drop_first=True
    )

    # Match Training Columns

    X_val = X_val.reindex(
        columns=model_load.feature_names_in_,
        fill_value=0
    )

    # Prediction

    prediction = model_load.predict(X_val)

    st.success(
        f"Predicted Units Sold: {round(prediction[0],2)}"
    )

