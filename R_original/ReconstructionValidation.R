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
setwd("~/GuntersvilleReconstruction/Validation/inputs")
options(max.print=1000)

###################
### Import data ###
###################

res_data = read.csv("Reservoir_2023_2024.csv", header = TRUE, sep = ',')
met_data = read.csv("BFN_met_2023_2024.csv", header = TRUE, sep = ',')
temp_data = read.csv("BFN_4_14_2023_2024.csv", header = TRUE, sep = ',')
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

reconstruction_validation <- final_temp_res_met %>% mutate(TA_ma = rollapply(TA, hyper_params_best_ma, mean, align = 'center', fill = NA, na.rm = TRUE),
                                            TD_ma = rollapply(TD, hyper_params_best_ma, mean, align = 'center', fill = NA, na.rm = TRUE),
                                            RW_ma = rollapply(RW, hyper_params_best_ma, mean, align = 'center', fill = NA, na.rm = TRUE),
                                            WHLA1_LS_ma = rollapply(WHLA1_LS, hyper_params_best_ma, mean, align = 'center', fill = NA, na.rm = TRUE)) %>%
  select(colnames(full_super$manual_selection)[colnames(full_super$manual_selection) != "TW"])
reconstruction_validation <- na.omit(reconstruction_validation)


variance_validation <- predict(model_reconstruction,reconstruction_validation[-1], type="sdeviation")
variance_validation_final <- variance_validation - model_reconstruction@scaling$y.scale$`scaled:center`
Predicted_validation <- predict(model_reconstruction, reconstruction_validation[-1])
upper_bound_validation <- Predicted_validation + 2*(variance_validation_final)
lower_bound_validation <- Predicted_validation - 2*(variance_validation_final)

d <- reconstruction_validation$date
d <- as_datetime(d, tz="America/Chicago")
date_range <- seq(min(d), max(d), by = 3600) 
missing_date <- date_range[!date_range %in% d]
missing_date_count <- length(missing_date)
missing_date_df <- as.data.frame(missing_date)
missing_date_df$missing_date <- as_datetime(missing_date_df$missing_date, tz="America/Chicago")
reconstruction_validation_df <- cbind(reconstruction_validation, Predicted_validation, upper_bound_validation, lower_bound_validation)
reconstruction_validation_df_merge_with_obs <- merge(reconstruction_validation_df,Guntersville_TW_data_pre,by="date")
reconstruction_validation_df_merge_with_obs <- reconstruction_validation_df_merge_with_obs %>% filter(date >= paste0(2023,'-','01','-','01') & date <= paste0(2024,'-','12','-','31'))
reconstruction_validation_df_merge_with_obs$month <- lubridate::month(reconstruction_validation_df_merge_with_obs$date)
reconstruction_validation_df_merge_with_obs$year <- lubridate::year(reconstruction_validation_df_merge_with_obs$date)

metric_simulation <- data.frame()
for (month in seq(1:12)){
  month_df <- reconstruction_validation_df_merge_with_obs[reconstruction_validation_df_merge_with_obs$month==as.numeric(month) & reconstruction_validation_df_merge_with_obs$date <= "2024-09-15 00:00" ,]
  KGE <- hydroGOF::KGE(month_df$Predicted_validation,month_df$TW)
  mNSE <- hydroGOF::mNSE(month_df$Predicted_validation,month_df$TW)
  NSE <- hydroGOF::NSE(month_df$Predicted_validation,month_df$TW)
  rPearson <- hydroGOF::rPearson(month_df$Predicted_validation,month_df$TW)
  results <- (c(month,KGE, mNSE, NSE, rPearson))
  metric_simulation <- rbind(metric_simulation,results)
}
colnames(metric_simulation) <- c('month', 'KGE', 'mNSE', 'NSE', 'rPearson')
write.csv(metric_simulation,"../outputs/monthly_metrics.csv", row.names = FALSE) # write out full prediction dataset
metric_simulation_melt <- melt(metric_simulation, id.vars = c('month'))
monthlabels <- month.name[metric_simulation$month]
ggplot(metric_simulation_melt) + geom_line(aes(x=as.factor(month), colour = variable, y=value, group=variable),size=1.5) + theme_bw() +
  scale_x_discrete(labels= monthlabels) +
  theme(axis.text.x = element_text(angle = 45, vjust = 0.9, hjust=1)) +xlab('') +
  scale_y_continuous(breaks = seq(0, 1, by = 0.1), limits = c(0, 1)) + geom_hline(yintercept = c(0,1), col='red', linetype="dashed" ) +
  theme(text=element_text(size=40)) + guides(colour=guide_legend(title="Metrics"))
ggsave("../outputs/Figures/monthly_metrics_plot.png", width = 70, height = 25, units = "cm")
  
metric_simulation_yearly <- data.frame()
for (year in c(2023,2024)){
  year_df <- reconstruction_validation_df_merge_with_obs[reconstruction_validation_df_merge_with_obs$year==as.numeric(year) & reconstruction_validation_df_merge_with_obs$date <= "2024-09-15 00:00" ,]
  KGE <- hydroGOF::KGE(year_df$Predicted_validation,year_df$TW)
  mNSE <- hydroGOF::mNSE(year_df$Predicted_validation,year_df$TW)
  NSE <- hydroGOF::NSE(year_df$Predicted_validation,year_df$TW)
  rPearson <- hydroGOF::rPearson(year_df$Predicted_validation,year_df$TW)
  results <- (c(year,KGE, mNSE, NSE, rPearson))
  metric_simulation_yearly <- rbind(metric_simulation_yearly,results)
}
colnames(metric_simulation_yearly) <- c('year', 'KGE', 'mNSE', 'NSE', 'rPearson')
write.csv(metric_simulation_yearly,"../outputs/yearly_metrics.csv", row.names = FALSE) # write out full prediction dataset

# Generate plots for each year in dataset
for (year in seq(2023,2024, by=1)) {
  reconstruction_validation_df_merge_with_obs %>%
    .[.$year==as.numeric(year) & .$date <= "2024-09-15 00:00",] %>%
    dplyr::rename('Upper Bound'= 'upper_bound_validation') %>%
    dplyr::rename('Lower Bound' = "lower_bound_validation") %>%
    ggplot() +
    geom_line(aes(x=date, y=Predicted_validation, color='Simulated')) +
    geom_ribbon(aes(x=date, ymin=`Lower Bound`, ymax=`Upper Bound`, fill="95% PI"), alpha=0.45, colour = NA) +
    scale_x_datetime(date_breaks = "1 month", date_labels =  "%b %Y") +
    geom_line(aes(x=date, y=TW, color='Observed')) +theme_bw() + theme(axis.text.x = element_text(angle = 45, vjust = 0.9, hjust=1)) + xlab("") + ylab("Water Temperature (degC)") +
    scale_y_continuous(breaks = seq(0, 35, by = 2), limits = c(0, 35)) + scale_colour_manual("", values = c("Observed"="red", "Simulated"="black")) +
    scale_fill_manual("",values=c("95% PI" = "blue")) + theme(text=element_text(size=40)) +
    scale_linetype_manual("",values=c("Missing"=1))
  ggsave(paste0("../outputs/Figures/reconstruction_validation_df_plot_",year,".png"), width = 70, height = 25, units = "cm")
}

