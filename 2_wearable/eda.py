from preprocess import df
import matplotlib.pyplot as plt
import seaborn as sns

def show_body_loc():
    # 除了head其他是non_head
    body_loc=df['body_location'].unique()
    for i in range(len(body_loc)):
        sns.kdeplot(df.loc[df['body_location']==body_loc[i], 'price'], fill=True, label=body_loc[i])
    plt.legend()
    plt.show()

def show_cat():
    # 除了entertain其他都是non_ente
    cat=df['category'].unique()
    for i in range(len(cat)):
        sns.kdeplot(df.loc[df['category']==cat[i],'price'],fill=True,label=cat[i])
    plt.legend()
    plt.show()

def show_corp_name():
    order = df.groupby('company_name')['price'].mean().sort_values().index
    sns.boxplot(x='company_name', y='price', data=df, order=order)
    plt.xticks(rotation=45)
    plt.title('Price Boxplot by company_name')
    plt.show()

def show_corp():
    # 并不是一个有用的特征，可以去除
    def map_cor(cor):
        c1 = ['Yoo', 'Smarthealth', 'Skechers', 'Pyle', 'Sportline', 'Casio', 'Lifetrak', 'Nike', 'Misfit', 'Fitbit']
        c2 = ['Golf Buddy', 'Pebble', 'Cogito', 'Jawbone', 'Runtastic', 'Ematic', 'Striiv', 'Withings', 'Papago']
        c3=['Polar', 'Garmin', 'Samsung', 'Motorola', 'Sony']
        
        if cor in c1:
            return 'corp1'
        elif cor in c2:
            return 'corp2'
        elif cor in c3:
            return 'corp3'
    df['company_name'] = df['company_name'].apply(map_cor)
    cat=df['company_name'].unique()
    for i in range(len(cat)):
        sns.kdeplot(df.loc[df['company_name']==cat[i],'price'],fill=True,label=cat[i])
    plt.legend()
    plt.show()

def show_country():
    # france_taiwan ,china, other查看city后选择city作为特征
    cat=df['company_country'].unique()
    for i in range(len(cat)):
        sns.kdeplot(df.loc[df['company_country']==cat[i],'price'],fill=False,label=cat[i])
    plt.xlim(0,6.75)
    plt.legend()
    plt.show()

def show_state():
    # Connecticut, NO, other
    cat=df['company_u_s_state'].unique()
    for i in range(len(cat)):
        sns.kdeplot(df.loc[df['company_u_s_state']==cat[i],'price'],fill=True,label=cat[i])
    plt.legend()
    plt.show()
    # order = df.groupby('company_u_s_state')['price'].median().sort_values().index
    # sns.boxplot(x='company_u_s_state', y='price', data=df, order=order)
    # plt.xticks(rotation=45)
    # plt.title('Price Boxplot by company_u_s_state')
    # plt.show()
    
def show_city():
    def map_city(ci):
        ci1 = ['Issy-les-Moulineaux', 'Taipei']
        ci2 = ['Hong Kong']
        ci3=['Los Angeles', 'Redwood City']
        
        if ci in ci1:
            return 'ci1'
        elif ci in ci2:
            return 'ci2'
        elif ci in ci3:
            return 'ci3'
        else:
            return 'ci5'
    df['company_city'] = df['company_city'].apply(map_city)
    cat=df['company_city'].unique()
    for i in range(len(cat)):
        sns.kdeplot(df.loc[df['company_city']==cat[i],'price'],fill=True,label=cat[i])
    plt.legend()
    plt.show()
    # order = df.groupby('company_city')['price'].median().sort_values().index
    # sns.boxplot(x='company_city', y='price', data=df, order=order)
    # plt.xticks(rotation=45)
    # plt.title('Price Boxplot by company_city')
    # plt.show()

if __name__== "__main__":
    print("*" * 100)
    show_state()
    print("*" * 100)
