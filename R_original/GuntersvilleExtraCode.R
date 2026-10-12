############ EXTRA Code - Unused ######################

# Plot test/train data for differenced set for RF experiments
plot(final_temp_res_met$date[-1],diff(final_temp_res_met$TW),col='black',type="p",lwd=.2,pch=16, ylab = "Water Temperature (degC)", xlab="Date", main="Guntersville Taildeck Water Temperature")
lines(test$date[-1],pred_test,col="red",type="p",lwd=.2) # test
lines(train$date,pred_train,col="blue",type="p",lwd=.2) # train

### To undifference data ####
pred_train_inv <- diffinv(pred_train, xi=62)

### Plot test GPR-Linear model data ###

model <- gausspr(TW~.,data=train[-1], kernel="vanilladot", variance.model=TRUE)
variance <- predict(model,test[-1], type="sdeviation")-model@scaling$y.scale$`scaled:center`
Predicted <- predict(model, test[-1])
upper_bound <- Predicted + 2*(variance)
lower_bound <- Predicted - 2*(variance)
test_df <- cbind(test, Predicted, upper_bound, lower_bound)
# plot
test_df_plot <- test_df[c(1,18:21)]
colnames(test_df_plot) <- c("date", "Observed", "Predicted", "Upper Bound", "Lower Bound")
ggplot(test_df_plot) + geom_point(aes(x=date, y=Observed, color="Observed"), size=0.5) +
  geom_line(aes(x=date, y=Predicted, color='Predicted')) +
  geom_ribbon(aes(x=date, ymin=`Lower Bound`, ymax=`Upper Bound`, fill="95% PI"), alpha=0.25, colour = NA) +
  scale_x_datetime(date_breaks = "1 month", date_labels =  "%b %Y") +
  theme_bw() + theme(axis.text.x = element_text(angle = 45, vjust = 0.9, hjust=1)) + xlab("") + ylab(" Water Temperature (degC)") +
  scale_y_continuous(breaks = seq(40, 100, by = 5)) + scale_colour_manual("", values = c("Observed"="red", "Predicted"="blue")) +
  scale_fill_manual("",values=c("95% PI" = "blue"))


GPR_final_temp_res <- varImp(gaussprLinear)
GPR_final_temp_res_data <- tibble::rownames_to_column(GPR_final_temp_res$importance)
colnames(GPR_final_temp_res_data) <- c("Variable", "Importance")
GPR_final_temp_res_data$Features <- 'final_temp_res'

GPR_final_temp <- varImp(gaussprLinear)
GPR_final_temp_data <- tibble::rownames_to_column(GPR_final_temp$importance)
colnames(GPR_final_temp_data) <- c("Variable", "Importance")
GPR_final_temp_data$Features <- 'final_temp'

GPR_final_met <- varImp(gaussprLinear)
GPR_final_met_data <- tibble::rownames_to_column(GPR_final_met$importance)
colnames(GPR_final_met_data) <- c("Variable", "Importance")
GPR_final_met_data$Features <- 'final_met'

GPR_final_temp_res_met <- varImp(gaussprLinear)
GPR_final_temp_res_met_data <- tibble::rownames_to_column(GPR_final_temp_res_met$importance)
colnames(GPR_final_temp_res_met_data) <- c("Variable", "Importance")
GPR_final_temp_res_met_data$Features <- 'final_temp_res_met'

GPR_final_res <- varImp(gaussprLinear)
GPR_final_res_data <- tibble::rownames_to_column(GPR_final_res$importance)
colnames(GPR_final_res_data) <- c("Variable", "Importance")
GPR_final_res_data$Features <- 'final_res'

GPR_final <- rbind(GPR_final_temp_res_met_data,GPR_final_res_data, GPR_final_met_data, GPR_final_temp_data, GPR_final_temp_res_data)

ggplot(GPR_final, aes(fill=Features, y=Importance, x=Variable)) + 
  geom_bar(position="dodge", stat="identity") + theme_bw() +
  theme(axis.text.x = element_text(angle = 45, vjust = 0.9, hjust=1))

pcr_varImp <- varImp(pcr)
pcr_varIMP_data <- tibble::rownames_to_column(pcr_varImp$importance)
colnames(pcr_varIMP_data) <- c("Variable", "Importance")
pcr_varIMP_data$Category <- ifelse(startsWith(pcr_varIMP_data$Variable,'BFN'), "firebrick2", ifelse(pcr_varIMP_data$Variable %in% c('TA_ma', 'TD_ma', 'RW_ma', 'RW', 'TD', 'TA', 'US'), 'forestgreen', 'blue'))
pcr_varIMP_data <- pcr_varIMP_data[order(pcr_varIMP_data$Importance),]
p3 <- ggplot(pcr_varIMP_data, aes(reorder(Variable, Importance), Importance, fill=Importance)) + 
  geom_bar(stat="identity") + theme_bw() +
  theme(legend.position="none") + coord_flip() + ggtitle('Principal Components Regression') +
  theme(axis.text.y = element_text(hjust = 1, colour = pcr_varIMP_data$Category)) +
  theme(legend.position = "bottom", legend.key.width = unit(5, "cm")) +
  scale_fill_continuous(breaks = seq(0,100,10))

glm_varImp <- varImp(glm)
glm_varIMP_data <- tibble::rownames_to_column(glm_varImp$importance)
colnames(glm_varIMP_data) <- c("Variable", "Importance")
glm_varIMP_data$Category <- ifelse(startsWith(glm_varIMP_data$Variable,'BFN'), "firebrick2", ifelse(glm_varIMP_data$Variable %in% c('TA_ma', 'TD_ma', 'RW_ma', 'RW', 'TD', 'TA', 'US'), 'forestgreen', 'blue'))
glm_varIMP_data <- glm_varIMP_data[order(glm_varIMP_data$Importance),]
p4 <- ggplot(glm_varIMP_data, aes(reorder(Variable, Importance), Importance, fill=Importance)) + 
  geom_bar(stat="identity") + theme_bw() +
  theme(legend.position="none") + coord_flip() + ggtitle('Generalized Linear Model') +
  theme(axis.text.y = element_text(hjust = 1, colour = glm_varIMP_data$Category)) +
  theme(legend.position = "bottom", legend.key.width = unit(5, "cm")) +
  scale_fill_continuous(breaks = seq(0,100,10))

ggarrange(p1, p2, p3, p4, ncol=2, nrow=2, common.legend = TRUE, legend="bottom")


############ GuntersvilePrediction.R ########################

#####################
#### Model Trials ###
#####################

# 70/30 split for test/train
no_row <- nrow(final_trial) # total number of rows
no_row_train <- round(1*no_row) # 20% of total number of rows
no_row_test <- no_row - no_row_train # 80% of total number of rows
train <- final_trial[1:no_row_train,] # sequentially take 20% for training
test <- final_trial[no_row_train:no_row,] # sequentially take 80% for test
y_train <- train$TW # Extract independent variable in training set
y_test <- test$TW

###################################
#### Support Vector Regression ####
###################################

validation_params <- trainControl(method = "timeslice", initialWindow = 360, horizon = 360, savePred = "final", verboseIter = T, returnResamp = "all")
set.seed(231) # for reproducibility
SVR_linear <- train(TW~.-date, data = train, method = "svmLinear", trControl = validation_params, preProcess="scale", tuneGrid = expand.grid(C = 10**(-6:-1)))
GPR_linear <- train(TW~.-date, data = train, method = "gaussprLinear", trControl = validation_params)

model<-GPR_linear
pred_test = predict(model, test)
pred_train = predict(model, train)
model_test_MSE = mean((pred_test - y_test) ^ 2)
model_train_MSE = mean((pred_train - y_train) ^ 2)
model_test_MSE
model_train_MSE
# Plot test/train data
plot(final$date,final_trial$TW,col='black',type="p",lwd=.2,pch=16, ylab = "Water Temperature (DEGF)", xlab="Date", main="Guntersville Taildeck Water Temperature")
lines(test$date,pred_test,col="green",type="p",lwd=.2) # test
lines(train$date,pred_train,col="blue",type="p",lwd=.2) # train


full <- cbind(test,pred_test)
full_sub <- subset(full, date > "2021-12-15" & date < "2021-12-25" )
plot(full_sub$date,full_sub$pred_test, col='red', ylim=c(52,64))
points(full_sub$date,full_sub$TW, col='black')
points(full_sub$date,full_sub$pred_test-(full_sub$pred_test[1]- full_sub$TW[1]), col='blue')

# Model testing against latest data #

new_data = read.csv("inputs/Guntersville_test_data.csv", header = TRUE, sep = ',', stringsAsFactors = TRUE)
new_data_preprocessed <- new_data %>%
  dplyr::rename("date" = "X") %>%
  mutate(date = mdy_hm(date, tz = "America/Chicago")) %>%
  select(date, WHLA1_HP, WHLA1_QI, GVDA1_HT, GVDA1_QT, TA, TD, RW, TW) %>%
  mutate(GVDA1_HT = na.approx(GVDA1_HT, na.rm = F, rule = 2)) %>%
  mutate(WHLA1_QI = na.approx(WHLA1_QI, na.rm = F, rule = 2)) %>%
  mutate(WHLA1_HP = na.approx(WHLA1_HP, na.rm = F, rule = 2)) %>%
  mutate(GVDA1_QT = na.approx(GVDA1_QT, na.rm = F, rule = 2)) %>%
  mutate(RW = replace(RW, RW > 50000, NA)) %>%
  mutate(TA = na.approx(TA, na.rm = F, maxgap=12)) %>%
  mutate(TD = na.approx(TD, na.rm = F, maxgap=12)) %>%
  mutate(RW = na.approx(RW, na.rm = F, maxgap=12)) %>%
  na.omit %>%
  arrange(date) %>%
  mutate(TA_ma=rollapply(TA,240, mean, align = 'right', fill = NA, na.rm = TRUE, partial = FALSE)) %>%
  # mutate(TA_ma = TA_ma*1.1) %>%
  mutate(TD_ma=rollapply(TD,792, mean, align = 'right', fill = NA, na.rm = TRUE, partial = FALSE)) %>%
  mutate(RW_ma=rollapply(RW,792, mean, align = 'right', fill = NA, na.rm = TRUE, partial = FALSE)) %>%
  na.omit() %>%
  select(-c(TA,TD, RW))

# Write out independent data that will be used to train Python-based Bayesian LM (Gaussian Process - Linear)
write.csv(new_data_preprocessed,"outputs/prediction_indepedent.csv", row.names = FALSE)

new_predict_GPR <- predict(GPR_linear, new_data_preprocessed)
new_predict_SVR <- predict(SVR_linear, new_data_preprocessed)
plot(new_data_preprocessed$date,new_data_preprocessed$TW)
lines(new_data_preprocessed$date,new_predict_GPR, col='blue')
lines(new_data_preprocessed$date,new_predict_SVR, col='red')
GPR_linear_variance <- gausspr(TW~.,data=new_data_preprocessed[-1], kernel="vanilladot", variance.model=TRUE)
new_predict_GPR_variance <- predict(GPR_linear_variance, new_data_preprocessed, type="sdeviation")
variance_final <- new_predict_GPR_variance - GPR_linear_variance@scaling$y.scale$`scaled:center`
upper_bound <- new_predict_GPR + 2*(variance_final)
lower_bound <- new_predict_GPR - 2*(variance_final)

# Check for missing dates/hours in reconstruction dataset
d <- new_data_preprocessed$date
d <- as_datetime(d, tz="America/Chicago")
date_range <- seq(min(d), max(d), by = 3600) 
missing_date <- date_range[!date_range %in% d]
missing_date_count <- length(missing_date)
missing_date_df <- as.data.frame(missing_date)
missing_date_df$missing_date <- as_datetime(missing_date_df$missing_date, tz="America/Chicago")
new_data_df <- cbind(new_data_preprocessed, new_predict_GPR, upper_bound, lower_bound)

new_data_df %>%
  select(c(1,10, 11, 12)) %>%
  dplyr::rename('Upper Bound'= 'upper_bound') %>%
  dplyr::rename('Lower Bound' = "lower_bound") %>%
  dplyr::rename('Predicted' = "new_predict_GPR") %>%
  ggplot() +
  geom_line(aes(x=date, y=Predicted, color='Predicted')) + geom_point(data=new_data_df, aes(x=date, y=TW, color="Observed"), size=1.5) +
  geom_ribbon(aes(x=date, ymin=`Lower Bound`, ymax=`Upper Bound`, fill="95% PI"), alpha=0.45, colour = NA) +
  scale_x_datetime(date_breaks = "1 month", date_labels =  "%b %Y") +
  theme_bw() + theme(axis.text.x = element_text(angle = 45, vjust = 0.9, hjust=1)) + xlab("") + ylab("Water Temperature (degf)") +
  scale_y_continuous(breaks = seq(35, 95, by = 5), limits = c(25, 95)) + scale_colour_manual("", values = c("Observed"="red", "Predicted"="black")) +
  scale_fill_manual("",values=c("95% PI" = "blue")) + theme(text=element_text(size=20))  +
  geom_segment(data=missing_date_df, aes(x = missing_date, y = rep(25,missing_date_count), xend = missing_date, yend = rep(30,missing_date_count), linetype="Missing"), color='orange', alpha=0.5) +
  scale_linetype_manual("",values=c("Missing"=1))
ggsave("../outputs/reconstruction_df_plot.png", width = 70, height = 25, units = "cm")

######## Forecast trials ################

forecast_data = read.csv("met_data.csv", header = TRUE, sep = ',', stringsAsFactors = TRUE)
forecast_data_pre <- forecast_data %>% mutate(date = mdy_hm(date, tz = "America/Mexico_City"))
forecast_data_pre <- na.omit(forecast_data_pre)
merged_forecast_data <- merge(temp_data_pre, forecast_data_pre, by="date")
forecast_data_final <- merged_forecast_data %>%
  arrange(date) %>%
  mutate(TA_ma=rollapply(TA,264,mean,align='right',fill=NA)) %>%
  mutate(TD_ma=rollapply(TD,744,mean,align='right',fill=NA)) %>%
  mutate(RW_ma=rollapply(RW,744,mean,align='right',fill=NA)) %>%
  #select(-c(TD,RW)) %>%
  na.omit()
row.names(forecast_data_final) <- NULL

sarima(temp_data_pre$TW, 1, 0, 0)
mod_Sarima <- sarima.for(TW_20220101$TW, 143, 1, 1, 0)
date1 <- "2022-01-01 12:00"
date2 <- "2022-01-08 12:00"

met_20220101 <- subset(forecast_data_final, date > date1 & date < date2)
met_20220102 <- subset(forecast_data_final, date > "2022-01-02 12:00" & date < "2022-01-09 12:00")
met_20220103 <- subset(forecast_data_final, date > "2022-01-03 12:00" & date < "2022-01-10 12:00")
met_20220104 <- subset(forecast_data_final, date > "2022-01-04 12:00" & date < "2022-01-11 12:00")
met_20220105 <- subset(forecast_data_final, date > "2022-01-05 12:00" & date < "2022-01-12 12:00")
met_20220106 <- subset(forecast_data_final, date > "2022-01-06 12:00" & date < "2022-01-13 12:00")
met_20220107 <- subset(forecast_data_final, date > "2022-01-07 12:00" & date < "2022-01-14 12:00")
met_20220108 <- subset(forecast_data_final, date > "2022-01-08 12:00" & date < "2022-01-15 12:00")
met_20220109 <- subset(forecast_data_final, date > "2022-01-09 12:00" & date < "2022-01-16 12:00")
met_20220110 <- subset(forecast_data_final, date > "2022-01-10 12:00" & date < "2022-01-17 12:00")
met_20220111 <- subset(forecast_data_final, date > "2022-01-11 12:00" & date < "2022-01-18 12:00")
met_20220112 <- subset(forecast_data_final, date > "2022-01-12 12:00" & date < "2022-01-19 12:00")
met_20220113 <- subset(forecast_data_final, date > "2022-01-13 12:00" & date < "2022-01-20 12:00")
met_20220114 <- subset(forecast_data_final, date > "2022-01-14 12:00" & date < "2022-01-21 12:00")
met_20220115 <- subset(forecast_data_final, date > "2022-01-15 12:00" & date < "2022-01-22 12:00")
met_20220116 <- subset(forecast_data_final, date > "2022-01-16 12:00" & date < "2022-01-23 12:00")
met_20220117 <- subset(forecast_data_final, date > "2022-01-17 12:00" & date < "2022-01-24 12:00")
met_20220118 <- subset(forecast_data_final, date > "2022-01-18 12:00" & date < "2022-01-25 12:00")
met_20220119 <- subset(forecast_data_final, date > "2022-01-19 12:00" & date < "2022-01-26 12:00")
met_20220120 <- subset(forecast_data_final, date > "2022-01-20 12:00" & date < "2022-01-27 12:00")
met_20220121 <- subset(forecast_data_final, date > "2022-01-21 12:00" & date < "2022-01-28 12:00")
met_20220122 <- subset(forecast_data_final, date > "2022-01-22 12:00" & date < "2022-01-29 12:00")
met_20220123 <- subset(forecast_data_final, date > "2022-01-23 12:00" & date < "2022-01-30 12:00")
met_20220124 <- subset(forecast_data_final, date > "2022-01-24 12:00" & date < "2022-01-31 12:00")
TW_20220101 <- subset(temp_data_pre, date > "2022-01-01 12:00" & date < "2022-01-31 12:00")
pred_20220101 <- predict(model, met_20220101)
pred_20220102 <- predict(model, met_20220102)
pred_20220103 <- predict(model, met_20220103)
pred_20220104 <- predict(model, met_20220104)
pred_20220105 <- predict(model, met_20220105)
pred_20220106 <- predict(model, met_20220106)
pred_20220107 <- predict(model, met_20220107)
pred_20220108 <- predict(model, met_20220108)
pred_20220109 <- predict(model, met_20220109)
pred_20220110 <- predict(model, met_20220110)
pred_20220111 <- predict(model, met_20220111)
pred_20220112 <- predict(model, met_20220112)
pred_20220113 <- predict(model, met_20220113)
pred_20220114 <- predict(model, met_20220114)
pred_20220115 <- predict(model, met_20220115)
pred_20220116 <- predict(model, met_20220116)
pred_20220117 <- predict(model, met_20220117)
pred_20220118 <- predict(model, met_20220118)
pred_20220119 <- predict(model, met_20220119)
pred_20220120 <- predict(model, met_20220120)
pred_20220121 <- predict(model, met_20220121)
pred_20220122 <- predict(model, met_20220122)
pred_20220123 <- predict(model, met_20220123)
pred_20220124 <- predict(model, met_20220124)


pred_20220101_bias <- data.frame(met_20220101$date, pred_20220101- (mean(pred_20220101[1:72]-met_20220101$TW[1:72])))
colnames(pred_20220101_bias) <- c("date", "2022-01-01 12:00")
pred_20220101_bias_melt <- melt(pred_20220101_bias, id="date")

pred_20220102_bias <-data.frame(met_20220102$date, pred_20220102- (mean(pred_20220102[1:72]-met_20220102$TW[1:72])))
colnames(pred_20220102_bias) <- c("date", "2022-01-02 12:00")
pred_20220102_bias_melt <- melt(pred_20220102_bias, id="date")

pred_20220103_bias <-data.frame(met_20220103$date, pred_20220103- (mean(pred_20220103[1:72]-met_20220103$TW[1:72])))
colnames(pred_20220103_bias) <- c("date", "2022-01-03 12:00")
pred_20220103_bias_melt <- melt(pred_20220103_bias, id="date")

pred_20220104_bias <-data.frame(met_20220104$date, pred_20220104- (mean(pred_20220104[1:72]-met_20220104$TW[1:72])))
colnames(pred_20220104_bias) <- c("date", "2022-01-04 12:00")
pred_20220104_bias_melt <- melt(pred_20220104_bias, id="date")

pred_20220105_bias <-data.frame(met_20220105$date, pred_20220105- (mean(pred_20220105[1:72]-met_20220105$TW[1:72])))
colnames(pred_20220105_bias) <- c("date", "2022-01-05 12:00")
pred_20220105_bias_melt <- melt(pred_20220105_bias, id="date")

pred_20220106_bias <-data.frame(met_20220106$date, pred_20220106- (mean(pred_20220106[1:72]-met_20220106$TW[1:72])))
colnames(pred_20220106_bias) <- c("date", "2022-01-06 12:00")
pred_20220106_bias_melt <- melt(pred_20220106_bias, id="date")

pred_20220107_bias <-data.frame(met_20220107$date, pred_20220107- (mean(pred_20220107[1:72]-met_20220107$TW[1:72])))
colnames(pred_20220107_bias) <- c("date", "2022-01-07 12:00")
pred_20220107_bias_melt <- melt(pred_20220107_bias, id="date")

pred_20220108_bias <-data.frame(met_20220108$date, pred_20220108- (mean(pred_20220108[1:72]-met_20220108$TW[1:72])))
colnames(pred_20220108_bias) <- c("date", "2022-01-08 12:00")
pred_20220108_bias_melt <- melt(pred_20220108_bias, id="date")

pred_20220109_bias <-data.frame(met_20220109$date, pred_20220109- (mean(pred_20220109[1:72]-met_20220109$TW[1:72])))
colnames(pred_20220109_bias) <- c("date", "2022-01-09 12:00")
pred_20220109_bias_melt <- melt(pred_20220109_bias, id="date")

pred_20220110_bias <-data.frame(met_20220110$date, pred_20220110- (mean(pred_20220110[1:72]-met_20220110$TW[1:72])))
colnames(pred_20220110_bias) <- c("date", "2022-01-10 12:00")
pred_20220110_bias_melt <- melt(pred_20220110_bias, id="date")

pred_20220111_bias <-data.frame(met_20220111$date, pred_20220111- (mean(pred_20220111[1:72]-met_20220111$TW[1:72])))
colnames(pred_20220111_bias) <- c("date", "2022-01-11 12:00")
pred_20220111_bias_melt <- melt(pred_20220111_bias, id="date")

pred_20220112_bias <-data.frame(met_20220112$date, pred_20220112- (mean(pred_20220112[1:72]-met_20220112$TW[1:72])))
colnames(pred_20220112_bias) <- c("date", "2022-01-12 12:00")
pred_20220112_bias_melt <- melt(pred_20220112_bias, id="date")

pred_20220113_bias <-data.frame(met_20220113$date, pred_20220113- (mean(pred_20220113[1:72]-met_20220113$TW[1:72])))
colnames(pred_20220113_bias) <- c("date", "2022-01-13 12:00")
pred_20220113_bias_melt <- melt(pred_20220113_bias, id="date")

pred_20220114_bias <-data.frame(met_20220114$date, pred_20220114- (mean(pred_20220114[1:72]-met_20220114$TW[1:72])))
colnames(pred_20220114_bias) <- c("date", "2022-01-14 12:00")
pred_20220114_bias_melt <- melt(pred_20220114_bias, id="date")

pred_20220115_bias <-data.frame(met_20220115$date, pred_20220115- (mean(pred_20220115[1:72]-met_20220115$TW[1:72])))
colnames(pred_20220115_bias) <- c("date", "2022-01-15 12:00")
pred_20220115_bias_melt <- melt(pred_20220115_bias, id="date")

pred_20220116_bias <-data.frame(met_20220116$date, pred_20220116- (mean(pred_20220116[1:72]-met_20220116$TW[1:72])))
colnames(pred_20220116_bias) <- c("date", "2022-01-16 12:00")
pred_20220116_bias_melt <- melt(pred_20220116_bias, id="date")

pred_20220117_bias <-data.frame(met_20220117$date, pred_20220117- (mean(pred_20220117[1:72]-met_20220117$TW[1:72])))
colnames(pred_20220117_bias) <- c("date", "2022-01-17 12:00")
pred_20220117_bias_melt <- melt(pred_20220117_bias, id="date")

pred_20220118_bias <-data.frame(met_20220118$date, pred_20220118- (mean(pred_20220118[1:72]-met_20220118$TW[1:72])))
colnames(pred_20220118_bias) <- c("date", "2022-01-18 12:00")
pred_20220118_bias_melt <- melt(pred_20220118_bias, id="date")

pred_20220119_bias <-data.frame(met_20220119$date, pred_20220119- (mean(pred_20220119[1:72]-met_20220119$TW[1:72])))
colnames(pred_20220119_bias) <- c("date", "2022-01-19 12:00")
pred_20220119_bias_melt <- melt(pred_20220119_bias, id="date")

pred_20220120_bias <-data.frame(met_20220120$date, pred_20220120- (mean(pred_20220120[1:72]-met_20220120$TW[1:72])))
colnames(pred_20220120_bias) <- c("date", "2022-01-20 12:00")
pred_20220120_bias_melt <- melt(pred_20220120_bias, id="date")

pred_20220121_bias <-data.frame(met_20220121$date, pred_20220121- (mean(pred_20220121[1:72]-met_20220121$TW[1:72])))
colnames(pred_20220121_bias) <- c("date", "2022-01-21 12:00")
pred_20220121_bias_melt <- melt(pred_20220121_bias, id="date")

pred_20220122_bias <-data.frame(met_20220122$date, pred_20220122- (mean(pred_20220122[1:72]-met_20220122$TW[1:72])))
colnames(pred_20220122_bias) <- c("date", "2022-01-22 12:00")
pred_20220122_bias_melt <- melt(pred_20220122_bias, id="date")

pred_20220123_bias <-data.frame(met_20220123$date, pred_20220123- (mean(pred_20220123[1:72]-met_20220123$TW[1:72])))
colnames(pred_20220123_bias) <- c("date", "2022-01-23 12:00")
pred_20220123_bias_melt <- melt(pred_20220123_bias, id="date")

pred_20220124_bias <-data.frame(met_20220124$date, pred_20220124- (mean(pred_20220124[1:72]-met_20220124$TW[1:72])))
colnames(pred_20220124_bias) <- c("date", "2022-01-24 12:00")
pred_20220124_bias_melt <- melt(pred_20220124_bias, id="date")

forecast_data <- rbind(pred_20220101_bias_melt,
                       pred_20220102_bias_melt,
                       pred_20220103_bias_melt,
                       pred_20220104_bias_melt,
                       pred_20220105_bias_melt,
                       pred_20220106_bias_melt,
                       pred_20220107_bias_melt,
                       pred_20220108_bias_melt,
                       pred_20220109_bias_melt,
                       pred_20220110_bias_melt,
                       pred_20220111_bias_melt,
                       pred_20220112_bias_melt,
                       pred_20220113_bias_melt,
                       pred_20220114_bias_melt,
                       pred_20220115_bias_melt,
                       pred_20220116_bias_melt,
                       pred_20220117_bias_melt,
                       pred_20220118_bias_melt,
                       pred_20220119_bias_melt,
                       pred_20220120_bias_melt,
                       pred_20220121_bias_melt,
                       pred_20220122_bias_melt,
                       pred_20220123_bias_melt,
                       pred_20220124_bias_melt
)
colnames(forecast_data) <- c("date", "Forecast", "value")
ggplot(forecast_data,aes(x=date, y=value, color=Forecast)) + geom_line() + geom_point(data=melt(TW_20220101, id="date"), aes(x=date, y=value), color="red", size=1.5) + 
  scale_x_datetime(date_breaks = "3 day", date_labels =  "%b %d %Y") + 
  theme_bw() + theme(axis.text.x = element_text(angle = 45, vjust = 0.9, hjust=1)) + xlab("") + ylab(" Water Temperature (degf)") +
  scale_y_continuous(breaks = seq(40, 60, by = 2))+ guides(color=guide_legend(ncol =1)) + theme(text=element_text(size=25))
ggsave("../outputs/reforecasts.png", width = 70, height = 25, units = "cm")