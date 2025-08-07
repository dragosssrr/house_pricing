from libraries import *

#LOAD+MERGE
df_test = pd.read_csv('F://ML//datas//house_prices//test.csv')
df_train = pd.read_csv('F://ML//datas//house_prices//train.csv')


print(df_test.shape)
print(df_train.shape)

#indicator column
df_train['is_train'] = 1
df_test['is_train'] = 0
df_test['SalePrice'] = np.nan


df_merged = pd.concat([df_train, df_test], axis = 0, ignore_index= True)
print(df_merged.shape)
df_merged.to_csv('F://ML//datas//house_prices//merged.csv')

#PREPROCESSING

#extract binary flags for missing features
df_merged['HasPool'] = df_merged['PoolQC'].notna().astype(int)
df_merged['HasFence'] = df_merged['Fence'].notna().astype(int)
df_merged['HasMiscFeature'] = df_merged['MiscFeature'].notna().astype(int)

#drop useless columns
df_merged.drop(['Id','Utilities','Condition2','RoofMatl','Alley','FireplaceQu','PoolQC','Fence','MiscFeature'], axis=1, inplace=True)


#Ordinal encoding
ordinal_map = {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}
ordinal_features = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC', 'KitchenQual', 'GarageQual', 'GarageCond']
for col in ordinal_features:
    df_merged[col] = df_merged[col].map(ordinal_map)

#Map binary feature
paved_map = {'N': 0, 'P': 1, 'Y': 2}
df_merged['PavedDrive'] = df_merged['PavedDrive'].map(paved_map)

#Fill missing values
fill_none = ['MasVnrType', 'BsmtQual', 'BsmtCond', 'BsmtExposure',
             'BsmtFinType1', 'BsmtFinType2', 'GarageType',
             'GarageFinish', 'GarageQual', 'GarageCond']
for col in fill_none:
    df_merged[col] = df_merged[col].fillna('None')

fill_mode = ['MSZoning', 'Exterior1st', 'Exterior2nd',
             'Electrical', 'KitchenQual', 'Functional', 'SaleType']
for col in fill_mode:
    df_merged[col] = df_merged[col].fillna(df_merged[col].mode()[0])

#Catch any remaining object columns and fill with "None" as fallback
categorical_feature = df_merged.select_dtypes(include='object').columns.tolist()
df_merged[categorical_feature] = df_merged[categorical_feature].fillna("None")

#One-hot encoding for nominal variables 
nominal_features = [
    'MSZoning', 'Street', 'LotShape', 'LandContour', 'LotConfig', 'LandSlope',
    'Neighborhood', 'Condition1', 'BldgType', 'HouseStyle', 'RoofStyle',
    'Exterior1st', 'Exterior2nd', 'MasVnrType', 'Heating', 'Foundation',
    'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2', 'CentralAir',
    'Electrical', 'Functional', 'GarageType', 'GarageFinish',
    'SaleType', 'SaleCondition'
]
df_merged = pd.get_dummies(df_merged, columns=nominal_features, drop_first=True)

print(df_merged.info())
print(df_train.select_dtypes(include='object').columns.tolist())


#safety check: filling NaNs
numeric_cols = df_merged.select_dtypes(include=[np.number]).columns
df_merged[numeric_cols] = df_merged[numeric_cols].fillna(df_merged[numeric_cols].median())


#replacing None values
df_merged.replace("None", np.nan, inplace=True)

#Fill numeric NaNs with median
numeric_cols = df_merged.select_dtypes(include=[np.number]).columns
df_merged[numeric_cols] = df_merged[numeric_cols].fillna(df_merged[numeric_cols].median())

#Encode any leftover object columns
leftover_objects = df_merged.select_dtypes(include='object').columns.tolist()
if leftover_objects:
    print("Encoding remaining object columns:", leftover_objects)
    df_merged = pd.get_dummies(df_merged, columns=leftover_objects, drop_first=True)

#split_back
df_train_clean = df_merged[df_merged['is_train'] == 1].copy()
df_test_clean = df_merged[df_merged['is_train'] == 0].copy()
df_train_clean.drop(columns=['is_train'], inplace = True)
df_test_clean.drop(columns=['is_train'], inplace = True)

#preprocessed_saving
df_merged.to_csv('F://ML//datas//house_prices//df_merged_clean.csv', index = False)
df_train_clean.to_csv('F://ML//datas//house_prices//df_train_clean.csv', index=False)
df_test_clean.to_csv('F://ML//datas//house_prices//df_test_clean.csv', index=False)

print("FINISHED")

