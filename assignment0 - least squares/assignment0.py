import numpy as np #type: ignore
import pandas as pd #type: ignore
import matplotlib.pyplot as plt # type: ignore
import seaborn as sns

sns.set_theme(style="darkgrid", palette="flare")

data = pd.read_csv('volcanoes_data_ses598_2026.csv')


x = data.iloc[:,3] #age
y = data.iloc[:,2] #dist

#raw scatter plot
plt.figure(figsize = (10, 6))
sns.scatterplot(data=data,
                x=data.iloc[:,3], 
                y=data.iloc[:,2],
                hue=data.iloc[:,2],
                palette="flare_r",
                #hue_norm=(data.iloc[:,3].min(), data.iloc[:,3].max()),
                legend=None)
plt.xlabel('age (millions of years)')
plt.ylabel('distance from hotspot (km)')
plt.title('age vs distance from hotspot')
plt.show()


#least squares estimate --> matrix creation : X = [1,1,1,...;x1,x2,x3...]^T
X = np.column_stack((np.ones(len(x)), x)) 

#moore-penrose inverse calculation
XT = X.T
XTX = XT @ X
XTX_inv = np.linalg.inv(XTX)
XTy = XT @ y
beta = XTX_inv @ XTy

#predicted values
y_hat = X @ beta
residuals = y -y_hat

#noise variance estimate
n = len(y)
p = X.shape[1]
sigma2_hat = (residuals @ residuals) /(n - p)
sigma_hat = np.sqrt(sigma2_hat)

# visualization
plt.figure(figsize = (10, 6))
sns.scatterplot(data=data,
                x=data.iloc[:,3], 
                y=data.iloc[:,2],
                hue=data.iloc[:,2],
                palette="flare_r",
                # hue_norm=(data.iloc[:,3].min(), data.iloc[:,3].max()),
                legend=None)

x_line = np.linspace(x.min(), x.max(), 100)
y_line = beta[0] + beta[1] * x_line

sns.lineplot(x=x_line, y=y_line, label=f"Least Squares Fit: y = {beta[1]:.2f}x + {beta[0]:.2f}", color = '#d14a61')

plt.xlabel('age (millions of years)')
plt.ylabel('distance from hotspot (km)')
plt.legend()
plt.show()

print(f"slope m = {beta[1]:.4f}")
print(f"Intercept b = {beta[0]:.4f}")
print(f"Noise std dev sigma = {sigma_hat:.4f}")