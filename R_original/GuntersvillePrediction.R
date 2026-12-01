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


cl <- makePSOCKcluster(detectCores() - 1)
registerDoParallel(cl)
setwd("~/GuntersvillePrediction/inputs")
options(max.print=1000)

###################
### Import data ###
###################

res_data = read.csv("../../GuntersvilleReconstruction/inputs/Reservoir_2010_2022.csv", header = TRUE, sep = ',', stringsAsFactors = TRUE)
met_data = read.csv("../../GuntersvilleReconstruction/inputs/BFN_met_2010_2022.csv", header = TRUE, sep = ',', stringsAsFactors = TRUE)
Guntersville_TW_data = read.csv("../../GuntersvilleReconstruction/inputs/TW.csv", header = TRUE, sep = ',', stringsAsFactors = TRUE)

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
  res_data %>% mutate(date = mdy_hm(date, tz = "America/Chicago"))
colSums(is.na(res_data_pre))
res_data_pre <- res_data_pre[!is.na(res_data_pre$date),] # remove rows where date is NA
colSums(is.na(res_data_pre))
res_data_pre <- res_data_pre %>%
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
  ) %>%
  mutate(GVDA1_HP = na.approx(GVDA1_HP, na.rm = F, rule = 2)) %>% # na.rm removes the error and rule=2 takes the last non-NA value when their isn't either a start or end value to interpolate between
  mutate(WHLA1_HP = na.approx(WHLA1_HP, na.rm = F, rule = 2)) %>%
  mutate(GVDA1_HT = na.approx(GVDA1_HT, na.rm = F, rule = 2)) %>%
  mutate(WHLA1_HT = na.approx(WHLA1_HT, na.rm = F, rule = 2)) %>%
  mutate(GVDA1_QG = replace_na(GVDA1_QG, 0)) %>% # For all non-natural flows, assume zero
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
  mutate(PP = replace(PP, PP > 4, NA)) %>%
  mutate(TA = na.approx(TA, na.rm = F, maxgap=12)) %>%
  mutate(TD = na.approx(TD, na.rm = F, maxgap=12)) %>%
  mutate(RW = na.approx(RW, na.rm = F, maxgap=12))
# PP/US/UD not approximated due to discreet nature of precipitation
# Rows with missing values after interpolation:
# date   TA   TD   PP   RW   US   UD 
# 0  877 2509 1654 1328 1668 1669 

full_data <- merge(x = res_data_pre, y = met_data_pre, by = "date")
full_data <- merge(x = full_data, y = Guntersville_TW_data_pre, by = "date")
# Check for missing data
colSums(is.na(full_data))
# date GVDA1_HP WHLA1_HP GVDA1_HT WHLA1_HT GVDA1_QG WHLA1_QG GVDA1_QS WHLA1_QS GVDA1_QT WHLA1_QT GVDA1_QI WHLA1_QI 
# 0        0        0        0        0        0        0        0        0        0        0        0        0 
# GVDA1_LS WHLA1_LS       TA       TD       PP       RW       US       UD       TW 
# 0        0        0        0       95        0       21       21        0 
# Remove missing data
full_data <- na.omit(full_data)

##########################################
#### Define train/test split function ####
##########################################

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
train_init <- as.data.frame(train_test_split(full_data)[1])
test_init <- as.data.frame(train_test_split(full_data)[2])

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
        # intialWindow = 120 for forecast model to reflect 5 day forecast requirement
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
        plot(full_data$date,full_data$TW,col='black',type="p",lwd=.2,pch=16, ylab = "Water Temperature (degC)", xlab="Date", main="Guntersville Taildeck Water Temperature",sub=paste0(method,'/',fixedWindow,'/',horizon))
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

# MLR_df_plot <- MLR_df %>%
#  filter(`MSE-Test`<=1.5, fixedWindow=='FALSE')
MLR_df_plot <- MLR_df
MLR_df_plot$varcount <- str_count(MLR_df_plot$variables,',')
MLR_df_plot$varcount <- MLR_df_plot$varcount +1
MLR_df_plot_mean <- interp(MLR_df_plot$horizon, MLR_df_plot$ma, MLR_df_plot$varcount, duplicate="strip", method='linear')
MLR_df_plot_mean_new <- interp(MLR_df_plot$horizon, MLR_df_plot$ma, MLR_df_plot$`MSE-Test`, duplicate="strip", method='linear')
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
### Moving Average: 288 hours
### Fixed Window: TRUE
### training horizon: <= 48 hours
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

##############################################################
#### Final data sets used for subsequent model evaluation ####
##############################################################

add_ma_features_subchain <- . %>% Add_ma_features(.,hyper_params_best_ma)

final_res_subchain <- full_data[c(1:15,22)] %>% add_ma_features_subchain()
final_res_train <- final_res_subchain %>% .[1] %>% as.data.frame()
final_res_test <- final_res_subchain %>% .[2] %>% as.data.frame()
final_res_full <- final_res_subchain %>% .[3] %>% as.data.frame()

final_met_subchain <- full_data[c(1, 16:22)] %>% add_ma_features_subchain()
final_met_train <- final_met_subchain %>% .[1] %>% as.data.frame()
final_met_test <- final_met_subchain %>% .[2] %>% as.data.frame()
final_met_full <- final_met_subchain %>% .[3] %>% as.data.frame()

final_res_met_subchain <- full_data %>% add_ma_features_subchain()
final_res_met_train <- final_res_met_subchain %>% .[1] %>% as.data.frame()
final_res_met_test <- final_res_met_subchain %>% .[2] %>% as.data.frame()
final_res_met_full <- final_res_met_subchain %>% .[3] %>% as.data.frame()

MLR_df_var_selection <- MLR_df %>%
  filter(fixedWindow == hyper_params_best_window, horizon <= hyper_params_best_horizon, ma == hyper_params_best_ma) %>%
  arrange(.,`MSE-Test`)
var_list <- strsplit(MLR_df_var_selection$variables[1],',')[[1]]
MLR_best_train <- final_res_met_train %>% select(date, all_of(var_list),TW)
MLR_best_test <- final_res_met_test %>% select(date, all_of(var_list), TW)
MLR_best_full <- final_res_met_full %>% select(date, all_of(var_list), TW)

column_names <- c("final_res",
                  "final_met",
                  "final_res_met",
                  "MLR_best")

train_super <- list(final_res_train, final_met_train, final_res_met_train, MLR_best_train)
names(train_super) <- column_names
test_super <- list(final_res_test, final_met_test, final_res_met_test, MLR_best_test)
names(test_super) <- column_names
full_super <- list(final_res_full, final_met_full, final_res_met_full, MLR_best_full)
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

#####################
#### Model Trials ###
#####################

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
model_test_mse_df <- metrics[,c(1,2,4)]
model_test_mse_df$model_test_MSE <- as.numeric(model_test_mse_df$model_test_MSE)
model_test_mse_norm <- (model_test_mse_df$model_test_MSE - min(model_test_mse_df$model_test_MSE, na.rm=TRUE)+0.001)/(max(model_test_mse_df$model_test_MSE, na.rm=TRUE)-min(model_test_mse_df$model_test_MSE, na.rm=TRUE)+0.001)
colnames(model_test_mse_df) <- c("Model", "Features", "Value")
ggplot(model_test_mse_df, aes(Model, Features, fill= Value)) + 
  scale_fill_continuous(low = 'blue', high = 'red') +
  geom_tile(color = "black") + geom_text(aes(label=round(Value,2)),colour='white',size=8) +
  ylab("")+ theme(text=element_text(size=40)) + theme(legend.title= element_blank()) + theme(legend.key.size = unit(2, 'cm')) +
  theme(axis.text.x = element_text(angle = 45, vjust = 0.9, hjust=1))
ggsave("../outputs/Figures/model_mse.png", width = 35, height = 20, units = "cm")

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
gaussprLinear_SA <- safs(x = subset(final_res_met_train, select = -c(TW,date)), y = final_res_met_train$TW, iters = 10, safsControl = safsctrl, method = "gaussprLinear")
pcr <- train(TW~., train_super$MLR_best[-1], method = "pcr", trControl = validation_params,  tuneGrid = expand.grid(ncomp = seq(1:(ncol(train_super$MLR_best)-1))))
svmLinear_MLRbest <- train(TW~., data = train_super$MLR_best[-1], method = "svmLinear", trControl = validation_params, preProcess="scale", tuneGrid = expand.grid(C = 10**(-6:-1)))
svmLinear_full <- train(TW~., data = train_super$final_res_met[-1], method = "svmLinear", trControl = validation_params, preProcess="scale", tuneGrid = expand.grid(C = 10**(-6:-1)))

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
