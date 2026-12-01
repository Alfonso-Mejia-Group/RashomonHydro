library(doParallel) # for parallelization
library(dplyr) # dataset manipulation
library(lubridate) # date manipulation and formatting
library(NISTunits) # unit conversion
library(zoo) # rollapply/na.approx() function for calculating moving averages
library(tidyr) # replace_na() function
library(caret) # advanced timeseries data splitting/model training
library(stringr) # concatenation/str_c() function
library(plotly) # plotting 3D hyper parameter convergence
library(interp) # interpolating for plot_ly() 3d visualization
library(reshape2) # melt() function for plotting in ggplot
library(ggplot2)
library(ggpubr) # combine grids with common legend: ggarange() function
library(hash) # storing key/value pairs

library(kernlab) # for direct call to gausspr() model, SVR models
library(rgl)
library(colourvalues)
library(hydroGOF) # Calculate bias(ME), MSE, RMSE, MAE, KGE, mNSE
library(pls) # PCR models


cl <- makePSOCKcluster(detectCores() - 1)
registerDoParallel(cl)
setwd("~/Thesis/GuntersvilleReconstruction/inputs")
options(max.print=1000)

###################
### Import data ###
###################

res_data = read.csv("Reservoir_2010_2022.csv", header = TRUE, sep = ',')
met_data = read.csv("BFN_met_2010_2022.csv", header = TRUE, sep = ',')
temp_data = read.csv("BFN_4_14_2010_2022.csv", header = TRUE, sep = ',')
Guntersville_TW_data = read.csv("TW.csv", header = TRUE, sep = ',')

########################################
### Preprocess/Interpolate/Fill Data ###
########################################

##################################################################################################
# While preprocessing/imputation is recommended to be performed after test/train split, this
# preprocessing is standard preprocessing in the field of hydrology and would be performed on
# raw data as it is generated.  Interpolation is limited to maximum gaps where both a beginning
# and an end value are present.  Rules for flows are also standard in water resources management
# Additionally, the variables are used can reasonably predicted due to either reservoir control 
# or long-memory process.  For this reason, we don't think this causes data leakage during model
# training
#
# date preprocessing: dates at time when daylight savings beginning contain an erroneous 2:00 which
# should be a 3:00.  Both as.POSIXCT() and mdy_hm() fail to parse since this time is not a real time
# in "America/Chicago".  Since this only happens once per year, row is omitted
###################################################################################################

Guntersville_TW_data_pre <- 
  Guntersville_TW_data %>% 
  mutate(date = mdy_hm(date, tz = "America/Chicago")) %>%
  mutate(TW = NISTdegFtOdegC(TW)) # Convert from degf to degC
colSums(is.na(Guntersville_TW_data_pre))
Guntersville_TW_data_pre <- na.omit(Guntersville_TW_data_pre)

res_data_pre <-
  res_data %>% mutate(date = mdy_hm(date, tz = "America/Chicago")) %>%
  mutate(GVDA1_HP = NISTftTOmeter(GVDA1_HP), # convert from ft to m
         WHLA1_HP = NISTftTOmeter(WHLA1_HP), # convert from ft to m
         GVDA1_HT = NISTftTOmeter(GVDA1_HT), # convert from ft to m
         WHLA1_HT = NISTftTOmeter(WHLA1_HT), # convert from ft to m
         GVDA1_QG = NISTcubFtPerSecTOcubMeterPerSec(GVDA1_QG), # convert from CFS to CMS
         WHLA1_QG = NISTcubFtPerSecTOcubMeterPerSec(WHLA1_QG), # convert from CFS to CMS
         GVDA1_QS = NISTcubFtPerSecTOcubMeterPerSec(GVDA1_QS), # convert from CFS to CMS
         WHLA1_QS = NISTcubFtPerSecTOcubMeterPerSec(WHLA1_QS), # convert from CFS to CMS
         GVDA1_QT = NISTcubFtPerSecTOcubMeterPerSec(GVDA1_QT), # convert from CFS to CMS
         WHLA1_QT = NISTcubFtPerSecTOcubMeterPerSec(WHLA1_QT), # convert from CFS to CMS
         GVDA1_QI = NISTcubFtPerSecTOcubMeterPerSec(GVDA1_QI), # convert from CFS to CMS
         WHLA1_QI = NISTcubFtPerSecTOcubMeterPerSec(WHLA1_QI), # convert from CFS to CMS
         GVDA1_LS = NISTcubFtPerSecTOcubMeterPerSec(GVDA1_LS), # convert from CFSD to CMSD with CFS to CMS conversion
         WHLA1_LS = NISTcubFtPerSecTOcubMeterPerSec(WHLA1_LS), # convert from CFSD to CMSD with CFS to CMS conversion
         )
colSums(is.na(res_data_pre))
res_data_pre <- res_data_pre[!is.na(res_data_pre$date),] # remove rows where date is NA
colSums(is.na(res_data_pre))
res_data_pre <- res_data_pre %>%
  mutate(GVDA1_HP = na.approx(GVDA1_HP, na.rm = F, rule = 2)) %>% # na.rm removes the error and rule=2 takes the last non-NA value when their isn't either a start or end value to interpolate between
  mutate(WHLA1_HP = na.approx(WHLA1_HP, na.rm = F, rule = 2)) %>%
  mutate(GVDA1_HT = na.approx(GVDA1_HT, na.rm = F, rule = 2)) %>%
  mutate(WHLA1_HT = na.approx(WHLA1_HT, na.rm = F, rule = 2)) %>%
  mutate(GVDA1_QG = replace_na(GVDA1_QG, 0)) %>% # for all non-natural flows, assume zero
  mutate(WHLA1_QG = replace_na(WHLA1_QG, 0)) %>%
  mutate(GVDA1_QS = replace_na(GVDA1_QS, 0)) %>%
  mutate(WHLA1_QS = replace_na(WHLA1_QS, 0)) %>%
  mutate(GVDA1_QT = GVDA1_QG + GVDA1_QS) %>% # QT = QS + QG
  mutate(WHLA1_QT = WHLA1_QG + WHLA1_QS) %>%
  mutate(GVDA1_QI = na.approx(GVDA1_QI, na.rm = F, rule = 2)) %>%
  mutate(WHLA1_QI = na.approx(WHLA1_QI, na.rm = F, rule = 2)) %>%
  mutate(GVDA1_LS = na.approx(GVDA1_LS, na.rm = F, rule = 2)) %>%
  mutate(WHLA1_LS = na.approx(WHLA1_LS, na.rm = F, rule = 2))

met_data_pre <-
  met_data %>% mutate(date = mdy_hm(date, tz = "America/Chicago")) %>%
  mutate(TA = NISTdegFtOdegC(TA), # Convert from degf to degC
         TD = NISTdegFtOdegC(TD), # Convert from degf to degC
         PP = NISTinchTOcm(PP)*10,
         US = NISTmilePerHourTOmeterPerSec(US), # convert from mph to m/s
         # RW is already in W/M2 and direction is in degrees
         ) 
colSums(is.na(met_data_pre))
met_data_pre <- met_data_pre[!is.na(met_data_pre$date),] # remove rows where date is NA
colSums(is.na(met_data_pre))
met_data_pre <- met_data_pre %>%
  mutate(RW = replace(RW, RW > 50000, NA)) %>%
  mutate(PP = replace(PP, PP > NISTinchTOcm(4)*10, NA)) %>%
  mutate(TA = na.approx(TA, na.rm = F, maxgap=12)) %>%
  mutate(TD = na.approx(TD, na.rm = F, maxgap=12)) %>%
  mutate(RW = na.approx(RW, na.rm = F, maxgap=12))
# PP/US/UD not approximated due to discreet nature of precipitation
# Rows with missing values after interpolation:
# date   TA   TD   PP   RW   US   UD 
# 0  877 2509 1654 1328 1668 1669 

temp_data_pre <- temp_data %>% 
  mutate(date = mdy_hm(date,tz="America/Chicago")) %>%
  mutate_at(vars(-("date")),NISTdegFtOdegC) # Convert all columns except date from degf to degc
temp_data_pre <- temp_data_pre[!is.na(temp_data_pre$date),] # remove rows where date is NA
temp_data_pre <- temp_data_pre %>%
  select(-c(BFN_14_half, BFN_14_three, BFN_14_five, BFN_14_seven, BFN_14_nine, BFN_14_eleven, BFN_14_thirteen, BFN_04_seventeen, BFN_14_twenty, BFN_14_fifteen)) %>%
  mutate(BFN_04_seven = replace(BFN_04_seven, BFN_04_seven > 94, NA)) %>%
  mutate(BFN_04_three = replace(BFN_04_three, date > "2012-10-13 21:00" & date < "2012-10-14 16:00", NA)) %>%
  mutate(BFN_04_three = replace(BFN_04_three, date > "2011-05-09 12:00" & date < "2011-05-11 16:00", NA)) %>%
  mutate(BFN_04_three = replace(BFN_04_three, date > "2011-04-30 16:00" & date < "2011-05-01 12:00", NA)) %>%
  mutate(BFN_04_twenty = replace(BFN_04_twenty, date > "2015-06-22 07:00" & date < "2015-06-23 12:00", NA)) %>%
  mutate(BFN_04_three = replace(BFN_04_three, date > "2015-05-21 04:00" & date < "2015-05-22 17:00", NA)) %>%
  mutate(BFN_04_three = replace(BFN_04_three, date > "2015-08-04 10:00" & date < "2015-08-05 12:00", NA)) %>%
  mutate(BFN_04_five = replace(BFN_04_five, date > "2015-08-04 10:00" & date < "2015-08-05 12:00", NA)) %>%
  mutate(BFN_04_seven = replace(BFN_04_seven, date > "2015-08-04 10:00" & date < "2015-08-05 12:00", NA)) %>%
  mutate(BFN_04_eleven = replace(BFN_04_eleven, date > "2015-08-04 10:00" & date < "2015-08-05 12:00", NA)) %>%
  mutate(BFN_04_thirteen = replace(BFN_04_thirteen, date > "2015-08-04 10:00" & date < "2015-08-05 12:00", NA)) %>%
  mutate(BFN_04_five = replace(BFN_04_five, date > "2017-05-30 19:00" & date < "2017-05-31 12:00", NA)) %>%
  mutate(BFN_04_three = replace(BFN_04_three, date > "2018-04-14 10:00" & date < "2018-04-17 13:00", NA)) %>%
  mutate(BFN_04_seven = replace(BFN_04_seven, date > "2018-04-17 10:00" & date < "2018-04-23 13:00", NA)) %>%
  mutate(BFN_04_twenty = replace(BFN_04_twenty, date > "2018-04-14 10:00" & date < "2018-04-17 13:00", NA)) %>%
  mutate(BFN_04_seven = replace(BFN_04_seven, date > "2018-10-20 10:00" & date < "2018-10-23 13:00", NA)) %>%
  mutate(BFN_04_half = na.approx(BFN_04_half, na.rm = F, rule = 2, maxgap=12)) %>%
  mutate(BFN_04_three = na.approx(BFN_04_three, na.rm = F, rule = 2, maxgap=12)) %>%
  mutate(BFN_04_five = na.approx(BFN_04_five, na.rm = F, rule = 2, maxgap=12)) %>%
  mutate(BFN_04_seven = na.approx(BFN_04_seven, na.rm = F, rule = 2, maxgap=12)) %>%
  mutate(BFN_04_nine = na.approx(BFN_04_nine, na.rm = F, rule = 2, maxgap=12)) %>%
  mutate(BFN_04_eleven = na.approx(BFN_04_eleven, na.rm = F, rule = 2, maxgap=12)) %>%
  mutate(BFN_04_thirteen = na.approx(BFN_04_thirteen, na.rm = F, rule = 2, maxgap=12)) %>%
  mutate(BFN_14_seventeen = na.approx(BFN_14_seventeen, na.rm = F, rule = 2, maxgap=12)) %>%
  mutate(BFN_04_twenty = na.approx(BFN_04_twenty, na.rm = F, rule = 2, maxgap=12))

# final datasets with all predictors
final_temp_res_met <- merge(x = res_data_pre, y = met_data_pre, by = "date")
final_temp_res_met <- merge(x = final_temp_res_met, y = temp_data_pre, by = "date")
final_temp_res_met <- merge(x = final_temp_res_met, y = Guntersville_TW_data_pre, by = "date")
final_temp_res_met <- na.omit(final_temp_res_met) # Full feature/data set
final_temp_res_met_nodate <- subset(final_temp_res_met, select=-date) # Full feature/data set (WITHOUT date)
final_temp_res_met_nodate_diff <- as.data.frame(lapply(final_temp_res_met_nodate, diff, lag=1)) # for RF models

########################################
### Define train/test split function ###
########################################

# 70/30 split for test/train (rather than 80/20) due to small amount of data
train_test_split <- function(df){
  no_row <- nrow(df) # total number of rows
  no_row_train <- round(0.3*no_row) # 30% of total number of rows
  no_row_test <- no_row - no_row_train # 70% of total number of rows
  train <- df[1:no_row_train,] # sequentially take 30% for training
  y_train <- train$TW # Extract independent variable in training set
  test <- df[no_row_train:no_row,] # sequentially take 70% for test
  y_test <- test$TW # Extract independent variable in test set
  return(list(train,test,y_train,y_test))
}

####################################
### MLR Subset feature selection ###
####################################

# Loop through different Stepwise regression methods, rollingforecast training parameters (horizon and fixedwindow), and moving averaged meteorological features
# to identify the best feature sets for further evaluation

# Define initial dataset 
train_init <- as.data.frame(train_test_split(final_temp_res_met)[1])
test_init <- as.data.frame(train_test_split(final_temp_res_met)[2])

# Initialize dataframe that will store parameter/feature selections as well as performance information (MSE)
MLR_df <- data.frame(MLR_Type=character(),
                     fixedWindow=logical(),
                     horizon=numeric(),
                     Variables=character(),
                     ma=numeric(),
                     test_MSE=numeric(),
                     train_MSE=numeric(),
                     stringsAsFactors=FALSE)

for (method in c("leapBackward","leapForward")){
  for (fixedWindow in c(TRUE,FALSE)){
    for (horizon in c(3,6,9,12, 24, 36, 48, 360, 720)){
      for (ma in seq(24,336,24)){
        train_sim <- train_init %>% 
          mutate(TA_ma = rollapply(TA, ma, mean, align = 'center', fill = NA, na.rm = TRUE),
          TD_ma = rollapply(TD, ma, mean, align = 'center', fill = NA, na.rm = TRUE),
          RW_ma = rollapply(RW, ma, mean, align = 'center', fill = NA, na.rm = TRUE),
          WHLA1_LS_ma = rollapply(WHLA1_LS, ma, mean, align = 'center', fill = NA, na.rm = TRUE)) %>%
          na.omit()
        test_sim <- test_init %>% 
          mutate(TA_ma = rollapply(TA, ma, mean, align = 'center', fill = NA, na.rm = TRUE),
          TD_ma = rollapply(TD, ma, mean, align = 'center', fill = NA, na.rm = TRUE),
          RW_ma = rollapply(RW, ma, mean, align = 'center', fill = NA, na.rm = TRUE),
          WHLA1_LS_ma = rollapply(WHLA1_LS, ma, mean, align = 'center', fill = NA, na.rm = TRUE)) %>%
          na.omit()
        y_train_sim <- train_sim$TW # Extract independent variable in training set
        y_test_sim <- test_sim$TW # Extract independent variable in test set
        validation_params <- trainControl(method = "timeslice", initialWindow = 360, horizon = horizon, savePred = "final", verboseIter = T, returnResamp = "all", fixedWindow = fixedWindow)
        num_var <- ncol(train_sim)-3 # maximum value without errors in any resamples
        MLR <- train(TW~., data=train_sim[-1], method = method, trControl = validation_params, tuneGrid = expand.grid(nvmax=c(1:num_var)))
        pred_test = predict(MLR, test_sim)
        pred_train = predict(MLR, train_sim)
        model_test_MSE = mean((pred_test - y_test_sim) ^ 2)
        model_train_MSE = mean((pred_train - y_train_sim) ^ 2)
        model_summary <- summary(MLR)
        model_var_selection <- as.data.frame(model_summary$which)
        model_var_selection$true_cols <- apply(model_var_selection[-1], 1, function(data)
          names(which(data == T)))
        vars <- tail(model_var_selection$true_cols,1)[[1]]
        results <- c(method, fixedWindow, horizon, str_c(vars, collapse = ","),ma,model_test_MSE, model_train_MSE)
        MLR_df <- rbind(MLR_df, results)
        plot(final_temp_res_met$date,final_temp_res_met$TW,col='black',type="p",lwd=.2,pch=16, ylab = "Water Temperature (degC)", xlab="Date", main="Guntersville Taildeck Water Temperature",sub=paste0(method,'/',fixedWindow,'/',horizon))
        lines(test_sim$date,pred_test,col="red",type="p",lwd=.2) # test
        lines(train_sim$date,pred_train,col="blue",type="p",lwd=.2) # train
      }
    }
  }
}
colnames(MLR_df) <- c('MLR_Type', 'fixedWindow', 'horizon', 'variables', 'ma','MSE-Test', 'MSE-Train')
write.csv(MLR_df,"../outputs/MLR_Feature_Analysis.csv", row.names = FALSE)
MLR_df$horizon <- as.numeric(MLR_df$horizon)
MLR_df$ma <- as.numeric(MLR_df$ma)
MLR_df$`MSE-Test` <- as.numeric(MLR_df$`MSE-Test`)
MLR_df$`MSE-Train` <- as.numeric(MLR_df$`MSE-Train`)

############################################################
### Plot variables to assess hyper parameter convergence ###
############################################################

MLR_df_plot <- MLR_df %>%
  filter(`MSE-Test`<=1.5, fixedWindow=='FALSE')
MLR_df_plot$varcount <- str_count(MLR_df_plot$variables,',')
MLR_df_plot$varcount <- MLR_df_plot$varcount +1
MLR_df_plot_mean <- interp(MLR_df_plot$horizon, MLR_df_plot$ma, MLR_df_plot$varcount, duplicate="mean")
MLR_df_plot_mean_new <- interp(MLR_df_plot$horizon, MLR_df_plot$ma, MLR_df_plot$`MSE-Test`, duplicate="mean")
plot_ly(x = MLR_df_plot_mean$x, y = MLR_df_plot_mean$y, z = MLR_df_plot_mean$z, colors='plasma') %>% add_surface(surfacecolor = MLR_df_plot_mean_new$z) %>%
  layout(scene = list(xaxis = list(title = "Training Horizon (hrs)"), yaxis = list(title = "Moving Average (hrs)"), zaxis = list(title = "Variable Count"))) %>%
  colorbar(nticks=10, title='MSE', cauto=FALSE, cmin=0.7, cmax=1)

hyper_params_best_ma <- MLR_df %>%
  filter(`MSE-Test` == min(`MSE-Test`)) %>%
  .[1,] %>%
  select('ma') %>%
  .$ma

hyper_params_best_window <- MLR_df %>%
  filter(`MSE-Test` == min(`MSE-Test`)) %>%
  .[1,] %>%
  select('fixedWindow') %>%
  .$fixedWindow %>%
  as.logical()

hyper_params_best_horizon <- 48

##################################
### Best hyper parameters ###
### Moving Average: 168 hours
### Fixed Window: TRUE
### training horizon: <= 48 hours
# The best horizon is 3, however horizon is a function of other hyper parameters.  In a visual analysis, horizon <=48 hours are best, so we choose 48
##################################

########################################
### Define function to add MA values ###
########################################

Add_ma_features <- function(df, ma){
  train <- as.data.frame(train_test_split(df)[1])
  test <- as.data.frame(train_test_split(df)[2])
  full <- as.data.frame(df)
  if("TA" %in% colnames(train))
  {
    TA_subchain <- . %>% mutate(TA_ma = rollapply(TA, ma, mean, align = 'center', fill = NA, na.rm = TRUE))
    train <- train %>% TA_subchain()
    test <- test %>% TA_subchain()
    full <- full %>% TA_subchain()
  }
  if("TD" %in% colnames(train))
  {
    TD_subchain <- . %>% mutate(TD_ma = rollapply(TD, ma, mean, align = 'center', fill = NA, na.rm = TRUE))
    train <- train %>% TD_subchain()
    test <- test %>% TD_subchain()
    full <- full %>% TD_subchain()
  }
  if("RW" %in% colnames(train))
  {
    RW_subchain <- . %>% mutate(RW_ma = rollapply(RW, ma, mean, align = 'center', fill = NA, na.rm = TRUE))
    train <- train %>% RW_subchain()
    test <- test %>% RW_subchain()
    full <- full %>% RW_subchain()
  }
  if("WHLA1_LS" %in% colnames(train))
  {
    WHLA1_LS_subchain <- . %>% mutate(WHLA1_LS_ma = rollapply(WHLA1_LS, ma, mean, align = 'center', fill = NA, na.rm = TRUE))
    train <- train %>% WHLA1_LS_subchain()
    test <- test %>% WHLA1_LS_subchain()
    full <- full %>% WHLA1_LS_subchain
  }
  train <- na.omit(train)
  y_train <- train$TW # Extract independent variable in training set
  test <- na.omit(test)
  y_test <- test$TW # Extract independent variable in test set
  full <- na.omit(full)
  y_full <- full$TW # Extract independent variable in test set
  return(list(train,test,full,y_train,y_test,y_full))
}

############################################################
### Final data sets used for subsequent model evaluation ###
############################################################

add_ma_features_subchain <- . %>% Add_ma_features(.,hyper_params_best_ma)

final_temp_subchain <- final_temp_res_met[c(1,22:32)] %>% add_ma_features_subchain()
final_temp_train <- final_temp_subchain %>% .[1] %>% as.data.frame()
final_temp_test <- final_temp_subchain %>% .[2] %>% as.data.frame()
final_temp_full <- final_temp_subchain %>% .[3] %>% as.data.frame()

final_res_subchain <- final_temp_res_met[c(1, 2:15, 32)] %>% add_ma_features_subchain()
final_res_train <- final_res_subchain %>% .[1] %>% as.data.frame()
final_res_test <- final_res_subchain %>% .[2] %>% as.data.frame()
final_res_full <- final_res_subchain %>% .[3] %>% as.data.frame()

final_met_subchain <- final_temp_res_met[c(1, 16:21,32)] %>% add_ma_features_subchain()
final_met_train <- final_met_subchain %>% .[1] %>% as.data.frame()
final_met_test <- final_met_subchain %>% .[2] %>% as.data.frame()
final_met_full <- final_met_subchain %>% .[3] %>% as.data.frame()

final_temp_res_subchain <- final_temp_res_met[c(1, 2:15, 22:32)] %>% add_ma_features_subchain()
final_temp_res_train <- final_temp_res_subchain %>% .[1] %>% as.data.frame()
final_temp_res_test <- final_temp_res_subchain %>% .[2] %>% as.data.frame()
final_temp_res_full <- final_temp_res_subchain %>% .[3] %>% as.data.frame()

final_temp_met_subchain <- final_temp_res_met[c(1,16:32)] %>% add_ma_features_subchain()
final_temp_met_train <- final_temp_met_subchain %>% .[1] %>% as.data.frame()
final_temp_met_test <- final_temp_met_subchain %>% .[2] %>% as.data.frame()
final_temp_met_full <- final_temp_met_subchain %>% .[3] %>% as.data.frame()

final_res_met_subchain <- final_temp_res_met[c(1, 2:21, 32)] %>% add_ma_features_subchain()
final_res_met_train <- final_res_met_subchain %>% .[1] %>% as.data.frame()
final_res_met_test <- final_res_met_subchain %>% .[2] %>% as.data.frame()
final_res_met_full <- final_res_met_subchain %>% .[3] %>% as.data.frame()

final_temp_res_met_subchain <- final_temp_res_met %>% add_ma_features_subchain()
final_temp_res_met_train <- final_temp_res_met_subchain %>% .[1] %>% as.data.frame()
final_temp_res_met_test <- final_temp_res_met_subchain %>% .[2] %>% as.data.frame()
final_temp_res_met_full <- final_temp_res_met_subchain %>% .[3] %>% as.data.frame()

MLR_df_var_selection <- MLR_df %>%
  filter(fixedWindow == hyper_params_best_window, horizon <= hyper_params_best_horizon, ma == hyper_params_best_ma) %>%
  arrange(.,`MSE-Test`)
var_list <- strsplit(MLR_df_var_selection$variables[1],',')[[1]]
MLR_best_train <- final_temp_res_met_train %>% select(date, all_of(var_list),TW)
MLR_best_test <- final_temp_res_met_test %>% select(date, all_of(var_list), TW)
MLR_best_full <- final_temp_res_met_full %>% select(date, all_of(var_list), TW)
manual_selection_train <- final_temp_res_met_train %>% select(-c(PP, UD, WHLA1_LS, WHLA1_QI, WHLA1_QS, WHLA1_QG, WHLA1_HP, GVDA1_QT, GVDA1_QG, GVDA1_HT, WHLA1_LS_ma))
manual_selection_test <- final_temp_res_met_test %>% select(-c(PP, UD, WHLA1_LS, WHLA1_QI, WHLA1_QS, WHLA1_QG, WHLA1_HP, GVDA1_QT, GVDA1_QG, GVDA1_HT, WHLA1_LS_ma))
manual_selection_full <- final_temp_res_met_full %>% select(-c(PP, UD, WHLA1_LS, WHLA1_QI, WHLA1_QS, WHLA1_QG, WHLA1_HP, GVDA1_QT, GVDA1_QG, GVDA1_HT, WHLA1_LS_ma))

column_names <- c("final_temp",
                  "final_res",
                  "final_met",
                  "final_temp_res",
                  "final_temp_met",
                  "final_res_met",
                  "final_temp_res_met",
                  "MLR_best",
                  "manual_selection")

train_super <- list(final_temp_train, final_res_train, final_met_train, final_temp_res_train, final_temp_met_train, final_res_met_train, final_temp_res_met_train, MLR_best_train, manual_selection_train)
names(train_super) <- column_names
test_super <- list(final_temp_test, final_res_test, final_met_test,final_temp_res_test, final_temp_met_test, final_res_met_test, final_temp_res_met_test, MLR_best_test, manual_selection_test)
names(test_super) <- column_names
full_super <- list(final_temp_full, final_res_full, final_met_full,final_temp_res_full, final_temp_met_full, final_res_met_full, final_temp_res_met_full, MLR_best_full, manual_selection_full)
names(full_super) <- column_names

################################
### Model Evaluation Function ##
################################

model_eval <- function(model, test, train, full, model_predict){
  test <- test %>% 
    data.frame(.) %>%
    rename_all(~stringr::str_replace(.,".*?[.]",""))
  train <- train %>% 
    data.frame(.) %>%
    rename_all(~stringr::str_replace(.,".*?[.]",""))
  full <- full %>% 
    data.frame(.) %>%
    rename_all(~stringr::str_replace(.,".*?[.]",""))
  # Make Predictions
  if(model_predict == 'S') {
    # 'S' standard model using predict()
    # 'SA' Simulated Annealing model using predict.gafs()
    # 'GA' Genetic Algorithm model using predict.gafs()
    pred_test = predict(model, test)
    pred_train = predict(model, train)
    pred_full = predict(model, full)
  } else {
    pred_test = predict.gafs(model, test)
    pred_train = predict.gafs(model, train)
    pred_full = predict.gafs(model, full)
  }
  # Convert prediction results to numeric variables
  pred_train <- as.numeric(pred_train)
  pred_test <- as.numeric(pred_test)
  pred_full <- as.numeric(pred_full)
  y_train <-  train %>% select(TW) # Extract independent variable in training set
  y_train <- as.numeric(y_train$TW)
  y_test <- test %>% select(TW) # Extract independent variable in training set
  y_test <- as.numeric(y_test$TW)
  y_full <- full %>% select(TW) # Extract independent variable in training set
  y_full <- as.numeric(y_full$TW)
  model_test_MSE = hydroGOF::mse(pred_test, y_test)
  model_train_MSE = hydroGOF::mse(pred_train, y_train)
  model_full_MSE = hydroGOF::mse(pred_full, y_full)
  model_test_RMSE = sqrt(model_test_MSE)
  model_train_RMSE = sqrt(model_train_MSE)
  model_full_RMSE = sqrt(model_full_MSE)
  model_test_MAE = hydroGOF::mae(pred_test, y_test)
  model_train_MAE = hydroGOF::mae(pred_train, y_train)
  model_full_MAE = hydroGOF::mae(pred_full, y_full)
  model_test_ME = hydroGOF::me(pred_test, y_test)
  model_train_ME = hydroGOF::me(pred_train, y_train)
  model_full_ME = hydroGOF::me(pred_full, y_full)
  return(c(model_train_MSE,
           model_test_MSE,
           model_full_MSE,
           model_train_RMSE,
           model_test_RMSE,
           model_full_RMSE,
           model_train_MAE,
           model_test_MAE,
           model_full_MAE,
           model_train_ME,
           model_test_ME,
           model_full_ME))
}

log_hyperparameters <- function(model, model_predict){
  if(model_predict == 'S' & model == 'svmLinear') {
    svr_epsilon <- svmLinear$finalModel@param$epsilon
    svr_C <- svmLinear$finalModel@param$C
    svr_b <- svmLinear$finalModel@b
    svr_nsV <- as.integer(svmLinear$finalModel@nSV)
    return(c(svr_epsilon, svr_C, svr_b, svr_nsV)) }
    if (model_predict == 'GA' & model == 'svmLinear_GA') {
      svr_epsilon <- svmLinear_GA$fit$finalModel@param$epsilon
      svr_C <- svmLinear_GA$fit$finalModel@param$C
      svr_b <- svmLinear_GA$fit$finalModel@b
      svr_nsV <- as.integer(svmLinear_GA$fit$finalModel@nSV)
      return(c(svr_epsilon, svr_C, svr_b, svr_nsV)) }
      if (model_predict == 'SA' & model == 'svmLinear_SA') {
        svr_epsilon <- svmLinear_SA$fit$finalModel@param$epsilon
        svr_C <- svmLinear_SA$fit$finalModel@param$C
        svr_b <- svmLinear_SA$fit$finalModel@b
        svr_nsV <- as.integer(svmLinear_SA$fit$finalModel@nSV)
        return(c(svr_epsilon, svr_C, svr_b, svr_nsV)) }
        if (model_predict == 'S' & model == 'glm') {
          glm_coef <- glm$finalModel$coefficients[[1]] 
          return(glm_coef) }
            if (model_predict == 'GA' & model == 'glm_GA') {
              glm_coef <- glm_GA$fit$finalModel$coefficients[[1]]
              return(glm_coef)}
              if (model_predict == 'SA' & model == 'glm_SA') {
                glm_coef <- glm_SA$fit$finalModel$coefficients[[1]] 
                return(glm_coef) }
                if (model_predict == 'S' & model == 'pcr') {
                  pcr_ncomp <- pcr$finalModel$ncomp 
                  return(pcr_ncomp) }
                  if (model_predict == 'GA' & model == 'pcr_GA') {
                    pcr_ncomp <- pcr_GA$fit$finalModel$ncomp
                    return(pcr_ncomp) }
                    if (model_predict == 'SA' & model == 'pcr_SA') {
                      pcr_ncomp <- pcr_SA$fit$finalModel$ncomp
                      return(pcr_ncomp) }
}

retry <- function(model, attempts){
  r <- NULL
  attempt <- 1
  while( is.null(r) && attempt <= attempts ) {
    attempt <- attempt + 1
    try(
      r <- model
    )
  } 
  return(r)
}

####################
### Model Trials ###
####################

# Initialize dataframe that will store parameter/feature selections as well as performance information (MSE)
metrics <- data.frame(model=character(),
                      features=character(),
                      model_train_MSE=numeric(),
                      model_test_MSE=numeric(),
                      model_full_MSE=numeric(),
                      model_train_RMSE=numeric(),
                      model_test_RMSE=numeric(),
                      model_full_RMSE=numeric(),
                      model_train_MAE=numeric(),
                      model_test_MAE=numeric(),
                      model_full_MAE=numeric(),
                      model_train_ME=numeric(),
                      model_test_ME=numeric(),
                      model_full_ME=numeric(),
                     stringsAsFactors=FALSE)

hyperparameters <- data.frame(model=character(),
                      features=character(),
                      svr_epsilon=numeric(),
                      svr_C=numeric(),
                      svr_b=numeric(),
                      svr_nSV=numeric(),
                      glm_coef=numeric(),
                      pcr_nComp=numeric(),
                      stringsAsFactors=FALSE)

j=1
set.seed(231)
gafsctrl <- gafsControl(functions = caretGA, method = "repeatedcv", verbose = TRUE, genParallel = TRUE, allowParallel = TRUE)
safsctrl <- safsControl(functions = caretSA, method = "repeatedcv", verbose = TRUE, allowParallel = TRUE)
validation_params <- trainControl(method = "timeslice", initialWindow = 360, horizon = hyper_params_best_horizon, savePred = "final", verboseIter = T, returnResamp = "none", fixedWindow = hyper_params_best_window)

for(i in train_super){
  svmLinear <- retry(train(TW~., data = i[-1], method = "svmLinear", trControl = validation_params, preProcess="scale", tuneGrid = expand.grid(C = 10**(-6:-1))),10)
  model_metrics <- model_eval(svmLinear, test_super[j], train_super[j], full_super[j], 'S')
  model_metrics <- c("svmLinear",names(train_super)[j],model_metrics)
  metrics <- rbind(metrics, model_metrics)
  log_hyperparameters('svmLinear', 'S')
  hyperparameters <- rbind(hyperparameters, c('svmLinear',names(train_super)[j], log_hyperparameters('svmLinear', 'S'),NA,NA))

  gaussprLinear <- retry(train(TW~., data = i[-1], method = "gaussprLinear", trControl = validation_params),10)
  model_metrics <- model_eval(gaussprLinear, test_super[j], train_super[j], full_super[j], 'S')
  model_metrics <- c("gaussprLinear",names(train_super)[j],model_metrics)
  metrics <- rbind(metrics, model_metrics)

  pcr <- retry(train(TW~., data=i[-1], method = "pcr", trControl = validation_params,  tuneGrid = expand.grid(ncomp = seq(1:(ncol(i)-1)))),10)
  model_metrics <- model_eval(pcr, test_super[j], train_super[j], full_super[j], 'S')
  model_metrics <- c("pcr",names(train_super)[j],model_metrics)
  metrics <- rbind(metrics, model_metrics)
  hyperparameters <- rbind(hyperparameters, c('pcr',names(train_super)[j],NA,NA,NA, NA,NA, log_hyperparameters('pcr', 'S')))

  glm <- retry(train(TW~., data=i[-1], method = "glm", trControl = validation_params),10)
  model_metrics <- model_eval(glm, test_super[j], train_super[j], full_super[j], 'S')
  model_metrics <- c("glm",names(train_super)[j],model_metrics)
  metrics <- rbind(metrics, model_metrics)
  hyperparameters <- rbind(hyperparameters, c('glm',names(train_super)[j],NA,NA,NA, NA,log_hyperparameters('glm', 'S'), NA))

  gaussprLinear_SA <- retry(safs(x = subset(i, select = -c(TW,date)), y = i$TW, iters = 10, safsControl = safsctrl, method = "gaussprLinear"),10)
  model_metrics <- model_eval(gaussprLinear_SA, test_super[j], train_super[j], full_super[j], 'SA')
  model_metrics <- c("gaussprLinear_SA",names(train_super)[j],model_metrics)
  metrics <- rbind(metrics, model_metrics)
  
  glm_SA <- retry(safs(x = subset(i, select = -c(TW,date)), y = i$TW, iters = 10, safsControl = safsctrl, method = "glm"),10)
  model_metrics <- model_eval(glm_SA, test_super[j], train_super[j], full_super[j], 'SA')
  model_metrics <- c("glm_SA",names(train_super)[j],model_metrics)
  metrics <- rbind(metrics, model_metrics)
  hyperparameters <- rbind(hyperparameters, c('glm_SA',names(train_super)[j],NA,NA,NA, NA,log_hyperparameters('glm_SA', 'SA'), NA))

  glm_GA <- retry(gafs(x = subset(i, select = -c(TW,date)), y = i$TW, iters = 10, gafsControl = gafsctrl, method = "glm"),10)
  model_metrics <- model_eval(glm_GA, test_super[j], train_super[j], full_super[j], 'GA')
  model_metrics <- c("glm_GA",names(train_super)[j],model_metrics)
  metrics <- rbind(metrics, model_metrics)
  hyperparameters <- rbind(hyperparameters, c('glm_GA',names(train_super)[j],NA,NA,NA, NA,log_hyperparameters('glm_GA', 'GA'), NA))

  svmLinear_SA <- retry(safs(x = subset(i, select = -c(TW,date)), y = i$TW, iters = 10, safsControl = safsctrl, method = "svmLinear"),10)
  model_metrics <- model_eval(svmLinear_SA, test_super[j], train_super[j], full_super[j], 'SA')
  model_metrics <- c("svmLinear_SA",names(train_super)[j],model_metrics)
  metrics <- rbind(metrics, model_metrics)
  hyperparameters <- rbind(hyperparameters, c('svmLinear_SA',names(train_super)[j], log_hyperparameters('svmLinear_SA', 'SA'),NA,NA))

  svmLinear_GA <- retry(gafs(x = subset(i, select = -c(TW,date)), y = i$TW, iters = 10, gafsControl = gafsctrl, method = "svmLinear"),20)
  model_metrics <- model_eval(svmLinear_GA, test_super[j], train_super[j], full_super[j], 'GA')
  model_metrics <- c("svmLinear_GA",names(train_super)[j],model_metrics)
  metrics <- rbind(metrics, model_metrics)
  hyperparameters <- rbind(hyperparameters, c('svmLinear_GA',names(train_super)[j], log_hyperparameters('svmLinear_GA', 'GA'),NA,NA))
  
  j=j+1
}

colnames(metrics)= c("model",
                     "features",
                     "model_train_MSE",
                     "model_test_MSE",
                     "model_full_MSE",
                     "model_train_RMSE",
                     "model_test_RMSE",
                     "model_full_RMSE",
                     "model_train_MAE",
                     "model_test_MAE",
                     "model_full_MAE",
                     "model_train_ME",
                     "model_test_ME",
                     "model_full_ME")
write.csv(metrics,"../outputs/model_metrics.csv", row.names = FALSE)

colnames(hyperparameters)= c("model",
                     "features",
                     "svr_epsilon",
                     "svr_C",
                     "svr_b",
                     "svr_nSV",
                     "glm_coef",
                     "pcr_nComp")
write.csv(hyperparameters,"../outputs/model_hyperparameters.csv", row.names = FALSE)

##############################
### Merge Results and plot ###
##############################

# Create key/value pairs for generated images
model_dict <- hash()
model_dict[["glm"]] <- "Generalized Linear Model"
model_dict[["pcr"]] <- "Principal Components Regression"
model_dict[["svmLinear"]] <- "Support Vector Regression (Linear)"
model_dict[["gaussprLinear"]] <- "Gaussian Process Regression (Linear)"
model_dict[["gaussprLinear_SA"]] <- "Gaussian Process Regression (Linear)\n with Simulated Annealing"
model_dict[["glm_SA"]] <- "Generalized Linear Model\n with Simulated Annealing"
model_dict[["glm_GA"]] <- "Generalized Linear Model\n with Genetic Algorithm"
model_dict[["svmLinear_SA"]] <- "Support Vector Regression (Linear)\n with Simulated Annealing"
model_dict[["svmLinear_GA"]] <- "Support Vector Regression (Linear)\n with Genetic Algorithm"

metrics_melt <- melt(metrics, id.vars = c('model', 'features'))
metrics_melt[c("DataSet", "Metric")] <- do.call(rbind, strsplit(as.character(metrics_melt$variable), "_"))[,c(2,3)]
metrics_melt$value <- as.numeric(metrics_melt$value)
precision=3
best_color <- 'red'
for (model_caret in unique(metrics_melt$model)){
  RMSE <- ggplot(subset(metrics_melt, Metric=='RMSE' & model==model_caret), aes(factor(DataSet, levels=c("train", "test", "full")), factor(features), fill= value)) + 
    geom_tile(colour = "white") + theme_bw() + theme(text=element_text(size=15))+ scale_fill_gradient(low="light blue", high='dark blue', trans='log') +
    geom_text(aes(label = round(value, precision)),colour = "white") + xlab("") + ylab("Feature Sets") + guides(fill=guide_legend(title="log(RMSE)")) +
    geom_text(aes(label = round(value, precision)),colour = best_color, subset(metrics_melt, Metric=='RMSE'& DataSet=='train' & model==model_caret) %>% filter(value == min(value))) +
    geom_text(aes(label = round(value, precision)),colour = best_color, subset(metrics_melt, Metric=='RMSE'& DataSet=='test' & model==model_caret) %>% filter(value == min(value))) +
    geom_text(aes(label = round(value, precision)),colour = best_color, subset(metrics_melt, Metric=='RMSE'& DataSet=='full' & model==model_caret) %>% filter(value == min(value)))
  MSE <- ggplot(subset(metrics_melt, Metric=='MSE' & model==model_caret), aes(factor(DataSet, levels=c("train", "test", "full")), factor(features), fill= value)) + 
    geom_tile(colour = "white") + theme_bw() + theme(text=element_text(size=15)) + scale_fill_gradient(low="light blue", high='dark blue', trans='log') +
    geom_text(aes(label = round(value, precision)),colour = "white")+ xlab("") + ylab("") + guides(fill=guide_legend(title="log(MSE)")) +
    geom_text(aes(label = round(value, precision)),colour = best_color, subset(metrics_melt, Metric=='MSE'& DataSet=='train' & model==model_caret) %>% filter(value == min(value))) +
    geom_text(aes(label = round(value, precision)),colour = best_color, subset(metrics_melt, Metric=='MSE'& DataSet=='test' & model==model_caret) %>% filter(value == min(value))) +
    geom_text(aes(label = round(value, precision)),colour = best_color, subset(metrics_melt, Metric=='MSE'& DataSet=='full' & model==model_caret) %>% filter(value == min(value)))
  ME <- ggplot(subset(metrics_melt, Metric=='ME' & model==model_caret), aes(factor(DataSet, levels=c("train", "test", "full")), factor(features), fill= value)) + 
    geom_tile(colour = "white") + theme_bw() + theme(text=element_text(size=15)) + scale_fill_gradient2(low = "dark blue", mid = "light blue", high = "dark blue", midpoint = 0) +
    geom_text(aes(label = round(value, precision)),colour = "white")+ xlab("Dataset") + ylab("") + guides(fill=guide_legend(title="ME")) +
    geom_text(aes(label = round(value, precision)),colour = best_color, subset(metrics_melt, Metric=='ME'& DataSet=='train' & model==model_caret) %>% filter(value == min(abs(value)))) +
    geom_text(aes(label = round(value, precision)),colour = best_color, subset(metrics_melt, Metric=='ME'& DataSet=='test' & model==model_caret) %>% filter(value == min(abs(value)))) +
    geom_text(aes(label = round(value, precision)),colour = best_color, subset(metrics_melt, Metric=='ME'& DataSet=='full' & model==model_caret) %>% filter(value == min(abs(value))))
  MAE <- ggplot(subset(metrics_melt, Metric=='MAE' & model==model_caret), aes(factor(DataSet, levels=c("train", "test", "full")), factor(features), fill= value)) + 
    geom_tile(colour = "white") + theme_bw() + theme(text=element_text(size=15)) + scale_fill_gradient(low="light blue", high='dark blue', trans='log') +
    geom_text(aes(label = round(value, precision)),colour = "white")+ xlab("Dataset")+ ylab("Feature Sets") + guides(fill=guide_legend(title="log(MAE)")) +
    geom_text(aes(label = round(value, precision)),colour = best_color, subset(metrics_melt, Metric=='MAE'& DataSet=='train' & model==model_caret) %>% filter(value == min(value))) +
    geom_text(aes(label = round(value, precision)),colour = best_color, subset(metrics_melt, Metric=='MAE'& DataSet=='test' & model==model_caret) %>% filter(value == min(value))) +
    geom_text(aes(label = round(value, precision)),colour = best_color, subset(metrics_melt, Metric=='MAE'& DataSet=='full' & model==model_caret) %>% filter(value == min(value)))
  metrics_plot <- ggarrange(RMSE, MSE, MAE, ME, align = 'hv')
  metrics_plot_an <- annotate_figure(metrics_plot, top = text_grob(model_dict[[model_caret]], color = "black", face = "bold", size = 14))
  ggsave(paste0("../outputs/Figures/metrics_plot_",model_caret,".png"), width = 50, height = 25, units = "cm")
}

# Heat map showing test MSE
model_test_mse = read.csv("../model_test_MSE.csv", header = TRUE, sep = ',')
model_test_mse_norm <- (model_test_mse[2:5] - min(model_test_mse[2:5], na.rm=TRUE)+0.001)/(max(model_test_mse[2:5], na.rm=TRUE)-min(model_test_mse[2:5], na.rm=TRUE)+0.001)
model_test_mse_norm <- log(model_test_mse_norm)
model_test_mse_norm$Features <- model_test_mse$X
model_test_mse_norm[model_test_mse_norm == -Inf] <- NA
model_test_mse_melt <- melt(model_test_mse)
model_test_mse_norm_melt <- melt(model_test_mse_norm)
colnames(model_test_mse_norm_melt) <- c("Features", "Model", "Value")
colnames(model_test_mse_melt) <- c("Features", "Model", "Value")
ggplot(model_test_mse_norm_melt, aes(Model, Features, fill= Value)) + 
  scale_fill_continuous(low = 'blue', high = 'red') +
  geom_tile(color = "black") + geom_text(aes(label=round(Value,2)),colour='white',size=10) +
  ylab("")+ theme(text=element_text(size=40)) + theme(legend.title= element_blank()) + theme(legend.key.size = unit(2, 'cm'))
ggsave("../outputs/Figures/model_mse.png", width = 35, height = 50, units = "cm")

#################################
### Generate top 10 CSV files ###
#################################

for (i in c('model_full_RMSE', 'model_test_RMSE', 'model_full_MSE', 'model_test_MSE')) {
  metrics_melt %>%
    subset(., variable == i) %>%
    select(-c(variable, DataSet, Metric)) %>%
    arrange(value) %>% 
    head(.,10) %>%
    write.csv(paste0('../outputs/metrics_table_',i,'.csv'),row.names = FALSE)
}

###########################
### Variable Importance ###
###########################

# Re-Run top 4 models (according to test and full MSE/RMSE) so they can be looped over for variable importance
svmLinear <- train(TW~., data = train_super$manual_selection[-1], method = "svmLinear", trControl = validation_params, preProcess="scale", tuneGrid = expand.grid(C = 10**(-6:-1)))
svmLinear_GA <- gafs(x = subset(manual_selection_train, select = -c(TW,date)), y = manual_selection_train$TW, iters = 10, gafsControl = gafsctrl, method = "svmLinear")
gaussprLinear <- train(TW~., data = train_super$manual_selection[-1], method = "gaussprLinear", trControl = validation_params)
pcr <- train(TW~., train_super$final_temp_met[-1], method = "pcr", trControl = validation_params,  tuneGrid = expand.grid(ncomp = seq(1:(ncol(train_super$final_temp_met)-1))))

varImp_results <- data.frame()
for (model_name in c('svmLinear', 'svmLinear_GA', 'pcr', 'gaussprLinear')) {
  if (model_name == 'svmLinear_GA') {
    model <- get(model_name)
    model <- model$fit
  } else {
    model <- get(model_name)
  }
  model_var_imp <- varImp(model, scale=FALSE, useModel = FALSE, nonpara = TRUE)
  var_imp_data <- tibble::rownames_to_column(model_var_imp$importance)
  colnames(var_imp_data) <- c("Variable", "Importance")
  var_imp_data$model <- model_name
  var_imp_data$Category <- ifelse(startsWith(var_imp_data$Variable,'BFN'), "firebrick2", ifelse(var_imp_data$Variable %in% c('TA_ma', 'TD_ma', 'RW_ma', 'RW', 'TD', 'TA', 'US', 'UD'), 'forestgreen', 'blue'))
  var_imp_data <- var_imp_data[order(var_imp_data$Importance),]
  varImp_results <- rbind(varImp_results, var_imp_data)
}

ggplot(varImp_results, aes(reorder(Variable, Importance), Importance, fill=Category)) + 
  geom_bar(stat="identity", colour="black", width=0.3) + theme_bw() +
  coord_flip() + ggtitle('LOESS Smoother-Based Variable Importance') +
  xlab('') + ylab(expression ("Coefficient of Determination"~R^2)) +
  scale_y_continuous(breaks = seq(0, max(varImp_results$Importance)+0.1, by = 0.1)) + theme(text=element_text(size=15)) +
  theme(panel.grid = element_line(colour="whitesmoke")) + 
  scale_fill_discrete("Categories", labels=c("Reservoir", "Water Temperature", "Meteorology")) +
  facet_wrap(vars(model)) + theme(strip.background = element_blank(), strip.placement = "outside")
ggsave("../outputs/Figures/var_imp.png", width = 50, height = 25, units = "cm")

####### Notes ############

# SVM training is relatively inexpensive - even with an expanded cost grid
# genetic algorithms are very slow
# simulated annealing is relatively quick
# traditional feature selection (forward, backward selection) is quick and gave better results than SA and GS

####################################################
### Build reconstruction dataset with best model ###
####################################################

# Despite SVR performing the best, we use GPR with "manual_selection" features for the final model to take advantage of confidence/prediction intervals

# Create full reconstruction data set based on finalized feature variables
reconstruction <- merge(x = temp_data_pre, y = met_data_pre, by = "date")
reconstruction <- merge(x = reconstruction, y = res_data_pre, by = "date")
reconstruction <- na.omit(reconstruction)
reconstruction <- reconstruction %>% mutate(TA_ma = rollapply(TA, hyper_params_best_ma, mean, align = 'center', fill = NA, na.rm = TRUE),
                         TD_ma = rollapply(TD, hyper_params_best_ma, mean, align = 'center', fill = NA, na.rm = TRUE),
                         RW_ma = rollapply(RW, hyper_params_best_ma, mean, align = 'center', fill = NA, na.rm = TRUE),
                         WHLA1_LS_ma = rollapply(WHLA1_LS, hyper_params_best_ma, mean, align = 'center', fill = NA, na.rm = TRUE)) %>%
                         select(colnames(full_super$manual_selection)[colnames(full_super$manual_selection) != "TW"])
reconstruction <- na.omit(reconstruction)

# It takes a long time to run so reconstruction dataset is partitioned
reconstruction_1 <- subset(reconstruction, date < "2012-01-01")
reconstruction_2 <- subset(reconstruction, date >= "2012-01-01" & date < "2015-01-01")
reconstruction_3 <- subset(reconstruction, date >= "2015-01-01" & date < "2018-01-01")
reconstruction_4 <- subset(reconstruction, date >= "2018-01-01" & date < "2021-01-01")
reconstruction_5 <- subset(reconstruction, date >= "2021-01-01")

# Generate/Plot final reconstruction with original gausspr() from Kernlab
model_reconstruction <- gausspr(TW~.,data=full_super$manual_selection[-1], kernel="vanilladot", variance.model=TRUE)
variance_1 <- predict(model_reconstruction,reconstruction_1[-1], type="sdeviation")
variance_2 <- predict(model_reconstruction,reconstruction_2[-1], type="sdeviation")
variance_3 <- predict(model_reconstruction,reconstruction_3[-1], type="sdeviation")
variance_4 <- predict(model_reconstruction,reconstruction_4[-1], type="sdeviation")
variance_5 <- predict(model_reconstruction,reconstruction_5[-1], type="sdeviation")
variance_pre <- c(variance_1, variance_2, variance_3, variance_4, variance_5)
variance_final <- variance_pre - model_reconstruction@scaling$y.scale$`scaled:center`
Predicted <- predict(model_reconstruction, reconstruction[-1])
upper_bound <- Predicted + 2*(variance_final)
lower_bound <- Predicted - 2*(variance_final)

# Check for missing dates/hours in reconstruction dataset
d <- reconstruction$date
d <- as_datetime(d, tz="America/Chicago")
date_range <- seq(min(d), max(d), by = 3600) 
missing_date <- date_range[!date_range %in% d]
missing_date_count <- length(missing_date)
missing_date_df <- as.data.frame(missing_date)
missing_date_df$missing_date <- as_datetime(missing_date_df$missing_date, tz="America/Chicago")
reconstruction_df <- cbind(reconstruction, Predicted, upper_bound, lower_bound)
write.csv(reconstruction_df,"../outputs/GVDA1_TW_reconstruction.csv", row.names = FALSE) # write out full prediction dataset
reconstruction_df_merge_with_obs <- merge(reconstruction_df,Guntersville_TW_data_pre,by="date")
write.csv(reconstruction_df_merge_with_obs,"../outputs/GVDA1_TW_reconstruction_withobs.csv", row.names = FALSE) # write out full prediction dataset
reconstruction_df_trimmed <- subset(reconstruction_df, date >= "2010-01-01") # plot 2010 onwards for figure

# Import historical forebay water temperatures to validate reconstruction
GUH_historical = read.csv("GUH_historical.csv", header = TRUE, sep = ',')
GUH_historical_final <- GUH_historical %>%
  dplyr::rename('date'= 'Collection.Date') %>%
  dplyr::rename('Sampled Water Temperature (degC)'= 'Water.Temperature..F.') %>%
  dplyr::rename('Sampled Depth (ft)'= 'Depth..ft.') %>%
  mutate(date = mdy_hm(date, tz = "America/Chicago")) %>%
  select(date, `Sampled Water Temperature (degC)`, `Sampled Depth (ft)`) %>%
  filter(`Sampled Depth (ft)` == 4.92126) %>%
  mutate(`Sampled Depth (ft)` = NISTftTOmeter(`Sampled Depth (ft)`)) %>% # convert from ft to m
  mutate(`Sampled Water Temperature (degC)` = NISTdegFtOdegC(`Sampled Water Temperature (degC)`)) %>% # convert from ft to m
  dplyr::rename('Sampled Depth (M)'= 'Sampled Depth (ft)') %>%
  mutate(`Sampled Depth (M)` = round(`Sampled Depth (M)`,2)) %>%
  mutate(`Sampled Depth (M)` = as.factor(`Sampled Depth (M)`))

# Generate plots for each year in dataset
for (year in seq(2010,2022, by=1)) {
  reconstruction_df %>%
    filter(date > paste0(year,'-','01','-','01') & date <= paste0(year,'-','12','-','31')) %>%
    dplyr::rename('Upper Bound'= 'upper_bound') %>%
    dplyr::rename('Lower Bound' = "lower_bound") %>%
    ggplot() +
    geom_line(aes(x=date, y=Predicted, color='Predicted')) +
    geom_ribbon(aes(x=date, ymin=`Lower Bound`, ymax=`Upper Bound`, fill="95% PI"), alpha=0.45, colour = NA) +
    scale_x_datetime(date_breaks = "1 month", date_labels =  "%b %Y") +
    geom_point(data=subset(GUH_historical_final, date > paste0(year,'-','01','-','01')  & date <= paste0(year,'-','12','-','31') ), aes(x=date, y=`Sampled Water Temperature (degC)`, shape=`Sampled Depth (M)`), color='red', size=3) +
    theme_bw() + theme(axis.text.x = element_text(angle = 45, vjust = 0.9, hjust=1)) + xlab("") + ylab("Water Temperature (degC)") +
    scale_y_continuous(breaks = seq(0, 35, by = 2), limits = c(0, 35)) + scale_colour_manual("", values = c("Observed"="red", "Predicted"="black")) +
    scale_fill_manual("",values=c("95% PI" = "blue")) + theme(text=element_text(size=40)) +
    scale_linetype_manual("",values=c("Missing"=1))
  ggsave(paste0("../outputs/Figures/reconstruction_df_plot_",year,".png"), width = 70, height = 25, units = "cm")
}

# Generate full Reconstruction Plot
reconstruction_df %>%
  dplyr::rename('Upper Bound'= 'upper_bound') %>%
  dplyr::rename('Lower Bound' = "lower_bound") %>%
  ggplot() +
  geom_line(aes(x=date, y=Predicted, color='Predicted')) + geom_point(data=reconstruction_df_merge_with_obs, aes(x=date, y=TW, color="Observed"), size=1.5) +
  geom_ribbon(aes(x=date, ymin=`Lower Bound`, ymax=`Upper Bound`, fill="95% PI"), alpha=0.45, colour = NA) +
  scale_x_datetime(date_breaks = "6 month", date_labels =  "%b %Y") +
  geom_point(data=GUH_historical_final, aes(x=date, y=`Sampled Water Temperature (degC)`, shape=`Sampled Depth (M)`), color='red', size=4, stroke=2) +
  scale_shape(solid=FALSE, guide = 'none') +
  theme_bw() + theme(axis.text.x = element_text(angle = 45, vjust = 0.9, hjust=1)) + xlab("") + ylab("Water Temperature (degC)") +
  scale_y_continuous(breaks = seq(2, 35, by = 3), limits = c(-2, 35)) + scale_colour_manual("", values = c("Observed"="red", "Predicted"="black")) +
  scale_fill_manual("",values=c("95% PI" = "blue")) + theme(text=element_text(size=40))  +
  geom_segment(data=missing_date_df, aes(x = missing_date, y = rep(-2,missing_date_count), xend = missing_date, yend = rep(0), linetype="Missing"), color='orange', alpha=0.5) +
  scale_linetype_manual("",values=c("Missing"=1))
ggsave("../outputs/Figures/reconstruction_df_plot_with_historicals.png", width = 70, height = 25, units = "cm")

# Reconstruction plot from 01/2021 and onward
reconstruction_df %>%
  filter(date >= '2021-01-01') %>%
  dplyr::rename('Upper Bound'= 'upper_bound') %>%
  dplyr::rename('Lower Bound' = "lower_bound") %>%
  ggplot() +
  geom_line(aes(x=date, y=Predicted, color='Predicted')) + geom_point(data=reconstruction_df_merge_with_obs, aes(x=date, y=TW, color="Observed"), size=1.5) +
  geom_ribbon(aes(x=date, ymin=`Lower Bound`, ymax=`Upper Bound`, fill="95% PI"), alpha=0.45, colour = NA) +
  scale_x_datetime(date_breaks = "1 month", date_labels =  "%b %Y") +
  theme_bw() + theme(axis.text.x = element_text(angle = 45, vjust = 0.9, hjust=1)) + xlab("") + ylab("Water Temperature (degC)") +
  scale_y_continuous(breaks = seq(2, 35, by = 3), limits = c(-2, 35)) + scale_colour_manual("", values = c("Observed"="red", "Predicted"="black")) +
  scale_fill_manual("",values=c("95% PI" = "blue")) + theme(text=element_text(size=40))
ggsave("../outputs/Figures/reconstruction_df_training_plot.png", width = 70, height = 25, units = "cm")

# Sub plot1
final_ds_sub <- reconstruction_df_merge_with_obs %>%
  filter(date > "2021-09-01" & date < "2021-09-14")
reconstruction_df %>%
  rename('Upper Bound'= 'upper_bound') %>%
  rename('Lower Bound' = "lower_bound") %>%
  filter(date > "2021-09-01" & date < "2021-09-14") %>%
  ggplot() +
  geom_line(aes(x=date, y=Predicted, color='Predicted')) + geom_point(data=final_ds_sub, aes(x=date, y=TW, color="Observed"), size=1.5) +
  geom_ribbon(aes(x=date, ymin=`Lower Bound`, ymax=`Upper Bound`, fill="95% PI"), alpha=0.45, colour = NA) +
  scale_x_datetime(date_breaks = "2 day", date_labels = "%b %d %Y") +
  theme_bw() + theme(axis.text.x = element_text(angle = 45, vjust = 1, hjust=1)) + xlab("") + ylab("Water Temperature (degC)") +
  scale_y_continuous(breaks = seq(25, 30, by = 1)) + scale_colour_manual("", values = c("Observed"="red", "Predicted"="black")) +
  scale_fill_manual("",values=c("95% PI" = "blue")) +  theme(text=element_text(size=40))
ggsave("../outputs/Figures/reconstruction_df_plot_sub.png", width = 50, height = 25, units = "cm")

# Sub plot 2
final_ds_sub2 <- reconstruction_df_merge_with_obs %>%
  filter(date > "2021-12-20" & date < "2022-01-15")
reconstruction_df %>%
  rename('Upper Bound'= 'upper_bound') %>%
  rename('Lower Bound' = "lower_bound") %>%
  filter(date > "2021-12-20" & date < "2022-01-15") %>%
  ggplot() +
  geom_line(aes(x=date, y=Predicted, color='Predicted')) + geom_point(data=final_ds_sub2, aes(x=date, y=TW, color="Observed"), size=1.5) +
  geom_ribbon(aes(x=date, ymin=`Lower Bound`, ymax=`Upper Bound`, fill="95% PI"), alpha=0.45, colour = NA) +
  scale_x_datetime(date_breaks = "3 day", date_labels = "%b %d %Y") +
  theme_bw() + theme(axis.text.x = element_text(angle = 45, vjust = 1, hjust=1)) + xlab("") + ylab("Water Temperature (degC)") +
  scale_y_continuous(breaks = seq(5, 20, by = 1)) + scale_colour_manual("", values = c("Observed"="red", "Predicted"="black")) +
  scale_fill_manual("",values=c("95% PI" = "blue")) + theme(text=element_text(size=40))
ggsave("../outputs/Figures/reconstruction_df_plot_sub2.png", width = 50, height = 25, units = "cm")

#########################
### Sensitivity Plots ###
#########################

### Check data availability during sensitivity studies ###
reconstruction_highflow_lowtemp <- subset(reconstruction_df, date >= "2013-06-01" & date <= "2013-07-15")
# [1] "2013-06-10 12:00:00 CDT" "2013-06-10 13:00:00 CDT" "2013-06-10 14:00:00 CDT" "2013-06-10 15:00:00 CDT"
# [5] "2013-06-10 16:00:00 CDT" "2013-06-10 17:00:00 CDT" "2013-06-10 18:00:00 CDT" "2013-06-10 19:00:00 CDT"
# [9] "2013-06-10 20:00:00 CDT" "2013-06-10 21:00:00 CDT" "2013-06-10 22:00:00 CDT" "2013-06-10 23:00:00 CDT"
# [13] "2013-06-11 00:00:00 CDT" "2013-06-11 01:00:00 CDT" "2013-06-11 02:00:00 CDT" "2013-06-11 03:00:00 CDT"
# [17] "2013-06-11 04:00:00 CDT" "2013-06-11 05:00:00 CDT" "2013-06-11 06:00:00 CDT" "2013-06-11 07:00:00 CDT"
# [21] "2013-06-11 08:00:00 CDT" "2013-06-12 13:00:00 CDT" "2013-06-27 13:00:00 CDT" "2013-06-30 23:00:00 CDT"
# [25] "2013-07-01 00:00:00 CDT"
reconstruction_highflow_hightemp <- subset(reconstruction_df, date >= "2018-05-01" & date <= "2018-06-15")
# [1] "2018-06-04 17:00:00 CDT"
reconstruction_lowflow_lowtemp <- subset(reconstruction_df, date >= "2012-06-01" & date <= "2012-08-01")
# [1] "2012-06-06 11:00:00 CDT" "2012-06-21 14:00:00 CDT" "2012-06-25 00:00:00 CDT" "2012-06-30 00:00:00 CDT"
# [5] "2012-06-30 23:00:00 CDT" "2012-07-01 00:00:00 CDT" "2012-07-03 09:00:00 CDT" "2012-07-20 12:00:00 CDT"
# [9] "2012-07-24 13:00:00 CDT" "2012-07-28 01:00:00 CDT" "2012-07-28 02:00:00 CDT" "2012-07-28 03:00:00 CDT"
# [13] "2012-07-28 04:00:00 CDT" "2012-07-28 05:00:00 CDT" "2012-07-28 06:00:00 CDT" "2012-07-28 07:00:00 CDT"
# [17] "2012-07-28 08:00:00 CDT" "2012-07-28 09:00:00 CDT" "2012-07-28 10:00:00 CDT" "2012-07-28 11:00:00 CDT"
# [21] "2012-07-28 12:00:00 CDT" "2012-07-28 13:00:00 CDT" "2012-07-28 14:00:00 CDT" "2012-07-28 15:00:00 CDT"
# [25] "2012-07-28 16:00:00 CDT" "2012-07-28 17:00:00 CDT" "2012-07-28 18:00:00 CDT" "2012-07-28 19:00:00 CDT"
# [29] "2012-07-28 20:00:00 CDT" "2012-07-28 21:00:00 CDT" "2012-07-28 22:00:00 CDT" "2012-07-28 23:00:00 CDT"
# [33] "2012-07-29 00:00:00 CDT" "2012-07-29 01:00:00 CDT" "2012-07-29 02:00:00 CDT" "2012-07-29 03:00:00 CDT"
# [37] "2012-07-29 04:00:00 CDT" "2012-07-29 05:00:00 CDT" "2012-07-29 06:00:00 CDT" "2012-07-29 07:00:00 CDT"
# [41] "2012-07-29 08:00:00 CDT" "2012-07-29 09:00:00 CDT" "2012-07-29 10:00:00 CDT" "2012-07-29 11:00:00 CDT"
# [45] "2012-07-29 12:00:00 CDT" "2012-07-29 13:00:00 CDT" "2012-07-29 14:00:00 CDT" "2012-07-29 15:00:00 CDT"
# [49] "2012-07-29 16:00:00 CDT" "2012-07-29 17:00:00 CDT" "2012-07-29 18:00:00 CDT" "2012-07-29 19:00:00 CDT"
# [53] "2012-07-29 20:00:00 CDT" "2012-07-29 21:00:00 CDT" "2012-07-29 22:00:00 CDT" "2012-07-29 23:00:00 CDT"
# [57] "2012-07-30 00:00:00 CDT" "2012-07-30 01:00:00 CDT" "2012-07-30 02:00:00 CDT" "2012-07-30 03:00:00 CDT"
# [61] "2012-07-30 04:00:00 CDT" "2012-07-30 05:00:00 CDT" "2012-07-30 06:00:00 CDT" "2012-07-30 07:00:00 CDT"
# [65] "2012-07-30 08:00:00 CDT" "2012-07-30 23:00:00 CDT" "2012-07-31 00:00:00 CDT"
reconstruction_lowflow_hightemp <- subset(reconstruction_df, date >= "2016-05-01" & date <= "2016-07-15")
# [1] "2016-05-07 12:00:00 CDT" "2016-05-07 13:00:00 CDT" "2016-05-23 16:00:00 CDT" "2016-06-13 20:00:00 CDT"
# [5] "2016-06-13 21:00:00 CDT" "2016-06-20 15:00:00 CDT"
d <- reconstruction_df$date
d <- as_datetime(d, tz="America/Chicago")
date_range <- seq(min(d), max(d), by = 3600) 
missing_date <- date_range[!date_range %in% d]
missing_date_count <- length(missing_date)
missing_date_df <- as.data.frame(missing_date)
missing_date_df$missing_date <- as_datetime(missing_date_df$missing_date, tz="America/Chicago")

# Sensitivity state plots
S1 <- reconstruction_df %>%
  dplyr::rename('Upper Bound'= 'upper_bound') %>%
  dplyr::rename('Lower Bound' = "lower_bound") %>%
  filter(date >= "2013-06-01" & date <= "2013-07-15") %>%
  ggplot() +
  geom_line(aes(x=date, y=Predicted, color='Predicted')) + 
  geom_ribbon(aes(x=date, ymin=`Lower Bound`, ymax=`Upper Bound`, fill="95% PI"), alpha=0.45, colour = NA) +
  scale_x_datetime(date_breaks = "5 day", date_labels =  "%b %Y", limits = c(as_datetime('2013-06-01', tz="America/Chicago"), as_datetime('2013-07-15', tz="America/Chicago"))) +
  theme_bw() + geom_point(data=GUH_historical_final, aes(x=date, y=`Sampled Water Temperature (degC)`, shape=`Sampled Depth (M)`), color='red', size=3) + theme(axis.text.x = element_text(angle = 45, vjust = 0.9, hjust=1)) + xlab("") + ylab("Water Temperature (degC)") +
  scale_y_continuous(breaks = seq(15, 35, by = 3), limits = c(15, 35)) + scale_colour_manual("", values = c("Observed"="red", "Predicted"="black")) +
  scale_fill_manual("",values=c("95% PI" = "blue")) + theme(text=element_text(size=15))  +
  geom_segment(data=missing_date_df, aes(x = missing_date, y = rep(15,missing_date_count), xend = missing_date, yend = rep(16,missing_date_count), linetype="Missing"), color='orange', alpha=0.5) +
  scale_linetype_manual("",values=c("Missing"=1)) + ggtitle("High Discharge/Low Air Temperature")
S2 <- reconstruction_df %>%
  dplyr::rename('Upper Bound'= 'upper_bound') %>%
  dplyr::rename('Lower Bound' = "lower_bound") %>%
  filter(date >= "2018-05-01" & date <= "2018-06-15") %>%
  ggplot() +
  geom_line(aes(x=date, y=Predicted, color='Predicted')) + 
  geom_ribbon(aes(x=date, ymin=`Lower Bound`, ymax=`Upper Bound`, fill="95% PI"), alpha=0.45, colour = NA) +
  scale_x_datetime(date_breaks = "5 day", date_labels =  "%b %Y", limits = c(as_datetime('2018-05-01', tz="America/Chicago"), as_datetime('2018-06-15', tz="America/Chicago"))) +
  theme_bw() + geom_point(data=GUH_historical_final, aes(x=date, y=`Sampled Water Temperature (degC)`, shape=`Sampled Depth (M)`), color='red', size=3) + theme(axis.text.x = element_text(angle = 45, vjust = 0.9, hjust=1)) + xlab("") + ylab("Water Temperature (degC)") +
  scale_y_continuous(breaks = seq(15, 35, by = 3), limits = c(15, 35)) + scale_colour_manual("", values = c("Observed"="red", "Predicted"="black")) +
  scale_fill_manual("",values=c("95% PI" = "blue")) + theme(text=element_text(size=15))  +
  geom_segment(data=missing_date_df, aes(x = missing_date, y = rep(15,missing_date_count), xend = missing_date, yend = rep(16,missing_date_count), linetype="Missing"), color='orange', alpha=0.5) +
  scale_linetype_manual("",values=c("Missing"=1)) + ggtitle("High Discharge/High Air Temperature")
S3 <- reconstruction_df %>%
  dplyr::rename('Upper Bound'= 'upper_bound') %>%
  dplyr::rename('Lower Bound' = "lower_bound") %>%
  filter(date >= "2012-06-01" & date <= "2012-08-01") %>%
  ggplot() +
  geom_line(aes(x=date, y=Predicted, color='Predicted')) + 
  geom_ribbon(aes(x=date, ymin=`Lower Bound`, ymax=`Upper Bound`, fill="95% PI"), alpha=0.45, colour = NA) +
  scale_x_datetime(date_breaks = "5 day", date_labels =  "%b %Y", limits = c(as_datetime('2012-06-01', tz="America/Chicago"), as_datetime('2012-08-01', tz="America/Chicago"))) +
  theme_bw() + geom_point(data=GUH_historical_final, aes(x=date, y=`Sampled Water Temperature (degC)`, shape=`Sampled Depth (M)`), color='red', size=3) + theme(axis.text.x = element_text(angle = 45, vjust = 0.9, hjust=1)) + xlab("") + ylab("Water Temperature (degC)") +
  scale_y_continuous(breaks = seq(15, 35, by = 3), limits = c(15, 35)) + scale_colour_manual("", values = c("Observed"="red", "Predicted"="black")) +
  scale_fill_manual("",values=c("95% PI" = "blue")) + theme(text=element_text(size=15))  +
  geom_segment(data=missing_date_df, aes(x = missing_date, y = rep(15,missing_date_count), xend = missing_date, yend = rep(16,missing_date_count), linetype="Missing"), color='orange', alpha=0.5) +
  scale_linetype_manual("",values=c("Missing"=1)) + ggtitle("Low Discharge/Low Air Temperature")
S4 <- reconstruction_df %>%
  dplyr::rename('Upper Bound'= 'upper_bound') %>%
  dplyr::rename('Lower Bound' = "lower_bound") %>%
  filter(date >= "2016-05-01" & date <= "2016-07-15") %>%
  ggplot() +
  geom_line(aes(x=date, y=Predicted, color='Predicted')) + 
  geom_ribbon(aes(x=date, ymin=`Lower Bound`, ymax=`Upper Bound`, fill="95% PI"), alpha=0.45, colour = NA) +
  scale_x_datetime(date_breaks = "5 day", date_labels =  "%b %Y", limits = c(as_datetime('2016-05-01', tz="America/Chicago"), as_datetime('2016-07-15', tz="America/Chicago"))) +
  theme_bw() + geom_point(data=GUH_historical_final, aes(x=date, y=`Sampled Water Temperature (degC)`, shape=`Sampled Depth (M)`), color='red', size=3) + theme(axis.text.x = element_text(angle = 45, vjust = 0.9, hjust=1)) + xlab("") + ylab("Water Temperature (degC)") +
  scale_y_continuous(breaks = seq(15, 35, by = 3), limits = c(15, 35)) + scale_colour_manual("", values = c("Observed"="red", "Predicted"="black")) +
  scale_fill_manual("",values=c("95% PI" = "blue")) + theme(text=element_text(size=15)) + 
  geom_segment(data=missing_date_df, aes(x = missing_date, y = rep(15,missing_date_count), xend = missing_date, yend = rep(16,missing_date_count), linetype="Missing"), color='orange', alpha=0.5) +
  scale_linetype_manual("",values=c("Missing"=1)) + ggtitle("Low Discharge/High Air Temperature")

ggarrange(S1, S2, S3, S4, ncol=2, nrow=2, common.legend = TRUE, legend="bottom")
ggsave("../outputs/reconstruction_state_plot.png", width = 70, height = 25, units = "cm")