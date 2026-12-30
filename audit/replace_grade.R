# A capacity-aware check in R. Indonesian histograms come from the independent
# CSV reader. The random cash-loan half uses a supplied aggregate histogram.
# Numerical verification only. Primary exact integer certificates are separate.
options(mc.cores=1L, digits=17, OutDec=".", warn=1)
a <- commandArgs(trailingOnly=TRUE)
stopifnot(length(a)==3L, !dir.exists(a[2]))
raw <- read.csv(a[1], check.names=FALSE, stringsAsFactors=FALSE)
raw <- raw[raw$I_pp>0 & !is.na(raw$I_pp),]
other <- read.csv(a[3],check.names=FALSE,stringsAsFactors=FALSE)
other <- other[other$I_pp>0,,drop=FALSE]
cols <- c("dataset","rule","group",paste0("P",0:6),paste0("Q",0:6),"I_pp")
names(other)[c(1,2,3)] <- c("dataset","group","rule")
stopifnot(nrow(raw)==2L,nrow(other)==3L)
for(z in raw$group)stopifnot(all(raw[raw$group==z,cols[4:17]]==other[other$group==z,cols[4:17]]))
raw <- rbind(raw[,cols],other[other$dataset=="cooperative",cols])
stopifnot(nrow(raw)==3L)
dir.create(a[2],recursive=TRUE)
front <- function(h,lim) {
    N <- sum(h)
    T <- sum(h[5:7])
    S <- sum(h*(0:6))
    z <- data.frame(n=0L,t=0L,s=0L)
    for (j in 0:6) {
        z <- unique(do.call(rbind,lapply(0:min(lim,h[j+1]), function(k){
            v <- z[z$n<=lim-k,,drop=FALSE]
            data.frame(n=v$n+k,t=v$t+k*(j>=4),s=v$s+k*j)
        })))
    }
    seen <- character()
    result <- list()
    for (i in 0:lim) {
        # Each possible number of upper grades among i replacements yields
        # a contiguous interval of possible sums, including grade repetitions.
        old <- z[z$n==i,,drop=FALSE]
        fresh <- do.call(rbind,lapply(0:i,function(j){
            v <- (4*j):(6*j+3*(i-j))
            data.frame(t=j,s=v)
        }))
        v <- unique(data.frame(t=T+as.vector(outer(fresh$t,old$t,"-")),
                               s=S+as.vector(outer(fresh$s,old$s,"-"))))
        key <- paste(v$t,v$s,sep="/")
        stopifnot(all(seen %in% key))
        result[[i+1L]] <- v[!key %in% seen,,drop=FALSE]
        seen <- key
    }
    result
}
gap <- function(m,p,n,q) {
    stopifnot(all(p>q & q>0 & p<1 & m<3 & n<3 & m>=n & m>6*p & n>6*q))
    b <- 2/3
    x <- (m-6*p)/3
    y <- (n-6*q)/3
    w <- 1-p-x
    W <- 1-q-y
    k <- (p*y-q*x)/(x+y+b*(p+q))
    a <- (m-6*p)/(1-p)
    l <- (n-4*q)/(1-q)
    ok <- a>l & a<n-q & k>(x*W-y*w)/(w+W) & k<x
    r <- ((1+b)*w+b*x)/((1+b)*W+b*y)
    cross <- w/(W-b*q)
    last <- x/(y+b*q)
    joint <- function(t){
        u <- pmin((W*t-w)/b,t*q,(x-t*y)/b)
        k*b*u/((1+t)*k+pmax(0,(1+b)*u-x+t*y))
    }
    ifelse(ok,100*(joint(cross)-pmax(joint(r),joint(last))),0)
}
audit <- list()
for(index in seq_len(nrow(raw))){
    v <- raw[index,,drop=FALSE]
    P <- as.numeric(v[1,paste0("P",0:6)])
    Q <- as.numeric(v[1,paste0("Q",0:6)])
    left <- front(P,12L)
    right <- front(Q,12L)
    for(k in 0:12){
        costs <- unlist(lapply(0:k,function(i){
            x <- left[[i+1]]
            y <- right[[k-i+1]]
            j <- rep(seq_len(nrow(x)),each=nrow(y))
            l <- rep(seq_len(nrow(y)),times=nrow(x))
            gap(x$s[j]/sum(P),x$t[j]/sum(P),y$s[l]/sum(Q),y$t[l]/sum(Q))
        }))
        simple <- if(P[4]>=k)gap((sum(P*(0:6))+k)/sum(P),(sum(P[5:7])+k)/sum(P),
                             sum(Q*(0:6))/sum(Q),sum(Q[5:7])/sum(Q)) else NA_real_
        stopifnot(all(is.finite(costs)),all(costs>=-1.e-12))
        if(k==0)stopifnot(abs(v$I_pp-min(costs))<1.e-10)
        audit[[length(audit)+1L]] <- data.frame(dataset=v$dataset,group=v$group,rule=v$rule,
            budget=k,feasible=length(costs),minimum_pp=min(costs),maximum_pp=max(costs),
            zero=sum(costs==0),below=sum(costs<0.01),P_three_to_four_pp=simple)
        if(any(costs==0))break
    }
}
final <- do.call(rbind,audit)
stopifnot(sum(!duplicated(final$group))==3L)
print(final[,c("group","budget","feasible","minimum_pp","zero","below","P_three_to_four_pp")],row.names=FALSE)
write.csv(final,file=file.path(a[2],"feasible.csv"),row.names=FALSE,quote=FALSE)
