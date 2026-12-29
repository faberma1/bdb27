a<-commandArgs(TRUE); f<-tempfile(fileext=".R"); knitr::purl(a[1],f,quiet=TRUE,documentation=0)
x<-readLines(f); x<-sub('fig_dir = "[^"]*"','fig_dir = NULL',x); x<-x[!grepl("opts_chunk",x)]; writeLines(x,f)
pdf(NULL); e<-globalenv(); sink("/dev/null"); source(f,local=e); sink()
keep<-intersect(strsplit(a[3],",")[[1]],ls(e)); cat("saved",keep,"\n"); saveRDS(mget(keep,envir=e),a[2])
