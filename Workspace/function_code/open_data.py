def create_dataset(path,users,file_name,replace_na=True):
    
    """
    Returns a MMASH dataframe with the data of all the users, indexed by user.
    Parameters
    ---------
    path : str
        Path of the DataPaper folder.
    users : list
        Names of the user folders.
    file_name : str
        Name of the csv file to read in each user folder (without extension).
    replace_na : bool
        If True, zeros are replaced with NaN.
    Returns
    ---------
    df_concat : pandas.DataFrame
        Concatenated data of all the users.
    """
    
    import pandas
    import numpy
    
    df_concat = pandas.DataFrame()
    for user in users:
        try:
            df = pandas.read_csv(path + '%s/%s.csv' %(user,file_name))
            df['user'] = user
            df_concat = pandas.concat([df_concat,df])
        except:
            print('NO data for %s'%user)
            pass
    
    del df_concat['Unnamed: 0']
    df_concat = df_concat.set_index('user')

    if replace_na == True:
        df_concat = df_concat.replace(0,numpy.nan)

    return(df_concat)