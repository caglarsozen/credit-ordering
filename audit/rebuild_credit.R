#!/usr/bin/env Rscript
# Independent aggregate reconstruction from the frozen rules, using base R.
# No model fitting, cutoff search, test-label tuning, or row-level export.

Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1",
           MKL_NUM_THREADS = "1", VECLIB_MAXIMUM_THREADS = "1")
options(mc.cores = 1L, digits = 17, OutDec = ".", warn = 1)
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
    stop("Usage: Rscript --vanilla rebuild_credit.R RAW_FOLDER NEW_OUT_FOLDER")
}
raw_folder <- normalizePath(args[1L], mustWork = TRUE)
out_folder <- args[2L]
if (!dir.exists(out_folder)) dir.create(out_folder, recursive = TRUE)
if (!dir.exists(out_folder) || length(list.files(out_folder, all.files = TRUE,
                                                no.. = TRUE)) != 0L) {
    stop("Output directory must be new or empty")
}

id_zip <- file.path(raw_folder, "indonesia.zip")
co_zip <- file.path(raw_folder, "cooperative.zip")
id_member <- "Indonesia Lending Fintech Dataset/Indonesia Fintech dataset.csv"
if (!identical(as.numeric(file.info(c(id_zip, co_zip))$size),
               c(27312185, 27381636))) {
    stop("Frozen archive size check failed")
}

# Literals transcribed from lock/lock.json and restricted/restricted.json.
# The SHA-256 records and the source archive identities are checked by the
# enclosing reproduction run. The base-R script checks dimensions and sizes.
direct_fields <- c("Numeric-145", "Numeric-128", "Numeric-127",
                   "Numeric-142", "Numeric-157", "Numeric-131")
direct_direction <- c(1, 1, -1, 1, 1, 1)
direct_auc <- c(0.900196953383479, 0.7767090721239902,
                0.23171320377622673, 0.6980571070302997,
                0.6588056261798033, 0.6417870706567811)
direct_cuts <- c(13.51351, 50.0, -16.6666666666667,
                 9.52380952380952, 4.651163, 10.1694915254237)

limited_fields <- c("Numeric-142", "Numeric-157", "Numeric-131",
                    "Numeric-130", "Numeric-125", "Numeric-154")
limited_direction <- c(1, 1, 1, 1, -1, 1)
limited_auc <- c(0.6980571070302997, 0.6588056261798033,
                 0.6417870706567811, 0.6332627784318124,
                 0.3714754081990383, 0.6268973235381494)
limited_fixed_cuts <- c(9.52380952380952, 4.651163, 10.1694915254237,
                        26.7415541824877, -5.263158, 9.210526)
limited_selected_cuts <- c(10.71429, 16.27907, 16.9491525423729,
                           26.7415541824877, -5.26315789473684, 9.210526)
limited_selected_quantiles <- c(0.85, 0.95, 0.95, 0.8, 0.9, 0.8)

rank_cuts <- list(
    limited_targeted = c(0.3804256569557552, 0.7269890577337476,
                         0.7797379173313185, 0.8129005401169787,
                         0.8542681135085216, 0.8820869364453027),
    limited_matched = c(0.5582444798925363, 0.6547095821789382,
                        0.734981319788431, 0.8129005401169787,
                        0.8542681135085216, 0.8820869364453027),
    limited_ordinary = c(0.5762390507374137, 0.6821478045504156,
                         0.7520499258388605, 0.8129005401169787,
                         0.8542681135085216, 0.9020016511348052),
    limited_middle = c(0.3804256569557552, 0.7269890577337476,
                       0.7659909957182437, 0.8129005401169787,
                       0.8542681135085216, 0.8820869364453027)
)
rank_rates <- list(
    limited_targeted = c(0.95, 0.25, 0.15, 0.10, 0.05, 0.03),
    limited_matched = c(0.64, 0.41500000000000004, 0.23500000000000001,
                         0.10, 0.05, 0.03),
    limited_ordinary = c(0.60, 0.35, 0.20, 0.10, 0.05, 0.02),
    limited_middle = c(0.95, 0.25, 0.175, 0.10, 0.05, 0.03)
)

co_fields <- c("hzk_max_dpd_3_lata_przed",
               "hzk_cnt_dpd_powyzej_0_dni_3_lata_przed",
               "bik_cnt_zapytania", "staz_ze_skok_mce", "dochod_mce_sum",
               "pozyczki_cnt_wyplaty_ost_12m")
co_cuts <- list(fixed = c(30, 10, 2, 24, 1300, 2),
                selected = c(10, 2, 4, 60, 1500, 1))

# Select columns while scanning directly from each archive member. This
# avoids a row-level extracted file and retaining anonymous unused fields.
read_fields <- function(zip_file, member, fields, expected_rows) {
    header_connection <- unz(zip_file, member, open = "rt")
    header_line <- tryCatch(readLines(header_connection, n = 1L, warn = FALSE),
                            finally = close(header_connection))
    if (length(header_line) != 1L) stop("Missing archive header")
    header_line <- sub("^\ufeff", "", header_line)
    header <- strsplit(header_line, ",", fixed = TRUE)[[1L]]
    header <- gsub('^"|"$', "", trimws(header))
    if (any(!nzchar(header))) {
        header[!nzchar(header)] <- paste0("__unused_", which(!nzchar(header)))
    }
    if (anyDuplicated(header) || !all(fields %in% header)) {
        stop("Missing or duplicate selected column names")
    }
    column_types <- ifelse(header %in% fields, "character", "NULL")
    connection <- unz(zip_file, member, open = "rt")
    on.exit(close(connection))
    data <- read.table(connection, header = FALSE, skip = 1L, sep = ",",
                       quote = '"', comment.char = "", col.names = header,
                       colClasses = column_types, row.names = NULL,
                       check.names = FALSE, fill = FALSE, strip.white = TRUE,
                       na.strings = c("", "NA", "N/A", "n/a", "NaN", "nan",
                                      "-NaN", "-nan", "NULL", "null", "None",
                                      "<NA>", "#NA", "#N/A", "#N/A N/A",
                                      "1.#IND", "-1.#IND", "1.#QNAN", "-1.#QNAN"),
                       encoding = "UTF-8")
    if (nrow(data) != expected_rows ||
        !identical(names(data), header[column_types != "NULL"])) {
        stop("Unexpected row count or input columns")
    }
    data[fields]
}

numeric_fields <- function(data, fields) {
    values <- lapply(fields, function(field) {
        values_text <- trimws(data[[field]])
        values <- suppressWarnings(as.numeric(values_text))
        if (any(!is.na(values_text) & is.na(values))) {
            stop(paste("Unrecognized numeric token in", field))
        }
        values[!is.finite(values)] <- NA_real_
        values
    })
    result <- do.call(cbind, values)
    colnames(result) <- fields
    result
}

decode_binary <- function(values) {
    values <- tolower(trimws(values))
    positive <- values %in% c("1", "1.0", "true", "yes", "bad", "npl")
    negative <- values %in% c("0", "0.0", "false", "no", "good", "pl")
    if (!all(positive | negative) || !any(positive) || !any(negative)) {
        stop("Missing, non-binary, or one-class outcome")
    }
    positive
}

orient <- function(values, direction) sweep(values, 2L, direction, `*`)

count_flags <- function(oriented_values, cuts) {
    reached <- sweep(oriented_values, 2L, cuts, `>=`)
    reached[is.na(reached)] <- FALSE
    as.integer(rowSums(reached))
}

count_cooperative <- function(values, cuts) {
    flags <- sweep(values, 2L, cuts, `>=`)
    flags[, 4L] <- values[, 4L] < cuts[4L]
    flags[, 5L] <- values[, 5L] < cuts[5L]
    flags[is.na(flags)] <- FALSE
    as.integer(rowSums(flags))
}

empirical_midrank <- function(train, values) {
    reference <- sort(train[is.finite(train)])
    if (length(reference) == 0L) stop("Empty training support")
    observed <- is.finite(values)
    rank <- rep(0.5, length(values))
    below <- findInterval(values[observed], reference, left.open = TRUE)
    at_or_below <- findInterval(values[observed], reference)
    rank[observed] <- (below + at_or_below) / (2 * length(reference))
    rank
}

rank_score <- function(train, values) {
    # Fixed field order and sequential additions keep rounding reproducible.
    total <- rep(0, nrow(values))
    for (j in seq_len(ncol(train))) {
        total <- total + empirical_midrank(train[, j], values[, j])
    }
    total / ncol(train)
}

rank_grade <- function(scores, cuts) {
    if (!all(diff(cuts) > 0)) stop("Non-distinct locked rank cutoffs")
    as.integer(rowSums(outer(scores, cuts, `>=`)))
}

auc <- function(values, event) {
    keep <- is.finite(values)
    rank <- rank(values[keep], ties.method = "average")
    y <- event[keep]
    n_event <- sum(y)
    n_other <- sum(!y)
    if (n_event == 0L || n_other == 0L) return(NA_real_)
    (sum(rank[y]) - as.double(n_event) * (n_event + 1) / 2) /
        (as.double(n_event) * n_other)
}

linear_quantile <- function(values, probability) {
    as.numeric(quantile(values, probability, type = 7L,
                        na.rm = TRUE, names = FALSE))
}

train_audit <- function(rule, fields, direction, frozen_auc, quantiles,
                        cuts, values, event, fit, valid, test) {
    result <- lapply(seq_along(fields), function(j) {
        x <- values[, fields[j]]
        actual_auc <- auc(x[fit], event[fit])
        direction_fit <- if (actual_auc >= 0.5) 1 else -1
        fitted_cut <- linear_quantile(direction_fit * x[fit], quantiles[j])
        data.frame(rule = rule, feature = fields[j],
                   direction_locked = direction[j], direction_rebuilt = direction_fit,
                   auc_locked = frozen_auc[j], auc_rebuilt = actual_auc,
                   quantile = quantiles[j], cut_locked = cuts[j],
                   cut_rebuilt = fitted_cut, cut_diff = fitted_cut - cuts[j],
                   missing_fit = sum(!is.finite(x[fit])),
                   missing_validation = sum(!is.finite(x[valid])),
                   missing_test = sum(!is.finite(x[test])),
                   direction_agrees = direction_fit == direction[j],
                   auc_agrees = abs(actual_auc - frozen_auc[j]) <= 1e-12,
                   cut_agrees = abs(fitted_cut - cuts[j]) <= 1e-12 * max(1, abs(cuts[j])))
    })
    do.call(rbind, result)
}

# Exact sign of integer product differences by base-2^16 splitting. Factors
# in these data are well below 2^40; component products and carries therefore
# remain exactly representable in a binary64 number. Only conversion of a
# large final integer to a double can round, without altering its sign.
product_difference <- function(left_a, left_b, right_a, right_b) {
    values <- c(left_a, left_b, right_a, right_b)
    if (any(abs(values) >= 2^40) || any(values != trunc(values))) {
        stop("Integer product factors exceed exact-splitting range")
    }
    base <- 2^16
    terms <- function(a, b) {
        ah <- floor(a / base)
        bh <- floor(b / base)
        al <- a - base * ah
        bl <- b - base * bh
        c(al * bl, ah * bl + bh * al, ah * bh)
    }
    difference <- terms(left_a, left_b) - terms(right_a, right_b)
    carry <- floor(difference[1L] / base)
    difference[1L] <- difference[1L] - carry * base
    difference[2L] <- difference[2L] + carry
    carry <- floor(difference[2L] / base)
    difference[2L] <- difference[2L] - carry * base
    difference[3L] <- difference[3L] + carry
    (difference[3L] * base + difference[2L]) * base + difference[1L]
}

gate_values <- function(NP, NQ, SP, SQ, TP, TQ) {
    # Common denominators for reflected lower-band endpoint masses.
    vP <- SP - 6 * TP
    vQ <- SQ - 6 * TQ
    wP <- 3 * (NP + TP) - SP
    wQ <- 3 * (NQ + TQ) - SQ
    A <- 3 * (TP * vQ - TQ * vP)
    B <- vP * wQ - vQ * wP
    first <- B - 6 * TQ * (NP - TP)
    second <- 3 * TQ * wP - first
    S <- wP * NQ + wQ * NP
    D <- vP * NQ + vQ * NP + 2 * (TP * NQ + TQ * NP)
    third <- product_difference(A, S, B, D)
    fourth <- product_difference(vP, D, A, NP)
    denominator <- 9 * NP * NQ
    c(G1 = first / denominator, G2 = second / denominator,
      G3 = third / (denominator * 3 * NP * NQ),
      G4 = fourth / (denominator * NP))
}

# Upper envelopes of normalized affine payoffs in prior pi=t/(1+t).
# Their difference is affine between the union of their line intersections.
line_knots <- function(lines) {
    knots <- c(0, 1)
    for (j in seq_len(nrow(lines) - 1L)) {
        for (k in seq.int(j + 1L, nrow(lines))) {
            slope <- lines[j, 2L] - lines[k, 2L]
            if (slope == 0) next
            intersection <- (lines[k, 1L] - lines[j, 1L]) / slope
            if (intersection > 0 && intersection < 1) knots <- c(knots, intersection)
        }
    }
    knots
}

upper_gap <- function(reference, constrained) {
    points <- unique(c(line_knots(reference), line_knots(constrained)))
    evaluate <- function(lines, pi) max(lines[, 1L] + pi * lines[, 2L])
    max(0, vapply(points, function(pi) evaluate(reference, pi) -
                   evaluate(constrained, pi), numeric(1)))
}

price_values <- function(region, m, p, n, q, gates) {
    beta <- 2 / 3
    if (region == "OUT") return(c(N_pp = NA, M_pp = NA, J_pp = NA, I_pp = NA))
    if (region == "B") return(c(N_pp = 0, M_pp = 0, J_pp = 0, I_pp = 0))
    if (region == "A") {
        x <- 1 - m / 3 + p / 3
        y <- 1 - n / 3 + q / 3
    } else {
        x <- (m - 6 * p) / 3
        y <- (n - 6 * q) / 3
    }
    w <- 1 - p - x
    W <- 1 - q - y
    zero <- c(0, 0)
    one <- c(1, -2)
    D0 <- c(x, -x - y)
    Dc <- c(p, -p - q)
    G <- D0 + Dc
    if (region == "D") {
        F <- D0 + beta * Dc
        reference <- rbind(zero, one, G, F)
    } else {
        reference <- rbind(zero, one, G, Dc)
    }
    if (region == "A") {
        increasing <- rbind(zero, one, Dc)
    } else {
        increasing <- rbind(zero, one, Dc, G - c(0, beta * q),
                            Dc + D0 / (1 + beta))
    }
    M <- upper_gap(reference, increasing)
    if (region == "D") return(100 * c(N_pp = 0, M_pp = M, J_pp = M, I_pp = 0))

    # Appendix B: intersection heights of the two minima in (lowcost).
    k_minus <- min((x * W - y * w) / (beta * (2 - p - q)),
                   q * x / (x + y + beta * q))
    k_plus <- min(p * y / (x + y + beta * p),
                  (p * y - q * x) / (x + y + beta * (p + q)))
    if (min(k_minus, k_plus) <= 0) stop("Nonpositive peak in strict A/C interior")
    N <- beta * k_minus * k_plus / (k_minus + k_plus)
    if (region == "A") return(100 * c(N_pp = N, M_pp = M, J_pp = M, I_pp = 0))

    # In C find the crossings from both increasing branches with D0/(1+beta)
    # and D0/beta. There is no assumption that the switch is interior.
    r <- max(((1 + beta) * w + beta * x) / ((1 + beta) * W + beta * y),
             x / (y + (1 + beta) * q))
    t_minus <- max((w + x) / (W + y), x / (y + beta * q))
    t_cross <- w / (W - beta * q)
    weights <- c(r, t_minus)
    if (r < t_cross && t_cross < t_minus) weights <- c(weights, t_cross)
    component <- function(t) {
        d0 <- x - t * y
        u <- max(0, min((t * W - w) / beta, t * q, d0 / beta))
        c(A = beta * u / (1 + t), B = max(0, (1 + beta) * u - d0) / (1 + t))
    }
    at_r <- component(r)
    at_minus <- component(t_minus)
    if (abs(at_r["A"] - M) > 1e-10 || abs(at_minus["A"] - beta * k_minus) > 1e-10) {
        stop("C payoff-envelope and crossing calculations disagree")
    }
    both <- vapply(weights, function(t) {
        ab <- component(t)
        as.numeric(k_plus * ab["A"] / (k_plus + ab["B"]))
    }, numeric(1))
    J <- max(both)
    increment <- J - max(N, M)
    if (all(gates > 0)) {
        # Appendix M: product formulas for the two positive price gaps.
        S <- w + W
        D <- x + y + beta * (p + q)
        A <- p * y - q * x
        E <- (1 + beta) * S + beta * (x + y)
        Z <- A * (S - beta * q) + D * gates["G2"]
        F <- p * (x + y) * (y + beta * q)
        gap1 <- beta * gates["G2"] * gates["G3"] / (Z * E)
        gap2 <- beta * q * A * gates["G1"] * gates["G4"] / (Z * F)
        exact_sign_increment <- as.numeric(min(gap1, gap2))
        if (exact_sign_increment <= 0 || abs(increment - exact_sign_increment) > 1e-10) {
            stop("C increment and the four-gate product calculation disagree")
        }
        increment <- exact_sign_increment
    } else {
        if (abs(increment) > 1e-10) stop("C increment violates the sign criterion")
        increment <- 0
        J <- max(N, M)
    }
    100 * c(N_pp = N, M_pp = M, J_pp = J, I_pp = increment)
}

summarize_grade <- function(dataset, rule, group, grade, event) {
    if (length(grade) != length(event) || anyNA(grade) ||
        !all(grade %in% 0:6) || !any(event) || !any(!event)) {
        stop("Invalid grades or one-class aggregation")
    }
    P <- as.double(tabulate(grade[event] + 1L, nbins = 7L))
    Q <- as.double(tabulate(grade[!event] + 1L, nbins = 7L))
    NP <- sum(P)
    NQ <- sum(Q)
    SP <- sum((0:6) * P)
    SQ <- sum((0:6) * Q)
    TP <- sum(P[5:7])
    TQ <- sum(Q[5:7])
    m <- SP / NP
    p <- TP / NP
    n <- SQ / NQ
    q <- TQ / NQ
    delta <- TP * NQ - TQ * NP
    nu_numerator <- (NQ - TQ) * SP - (NP - TP) * SQ
    lambda_numerator <- TP * SQ - TQ * SP
    domain <- TQ > 0 && delta > 0 && TP < NP &&
        6 * TP < SP && SP < 3 * NP && 6 * TQ < SQ && SQ < 3 * NQ &&
        SP * NQ >= SQ * NP
    region <- "OUT"
    if (domain) {
        region <- if (nu_numerator < 4 * delta) "A" else
            if (nu_numerator <= 6 * delta) "B" else
                if (lambda_numerator > 0) "C" else "D"
    }
    lambda <- if (delta == 0) NA_real_ else lambda_numerator / delta
    nu <- if (delta == 0) NA_real_ else nu_numerator / delta
    gates <- gate_values(NP, NQ, SP, SQ, TP, TQ)
    prices <- price_values(region, m, p, n, q, gates)
    if (domain && (all(gates > 0) != (prices["I_pp"] > 0))) {
        stop("Price and exact-sign gate mismatch")
    }
    counts <- c(setNames(P, paste0("P", 0:6)), setNames(Q, paste0("Q", 0:6)))
    row <- c(list(dataset = dataset, rule = rule, group = group),
             as.list(counts),
             list(m = m, p = p, n = n, q = q, domain = domain, region = region,
                  lambda = lambda, nu = nu), as.list(gates), as.list(prices))
    as.data.frame(row, check.names = FALSE, stringsAsFactors = FALSE)
}

calendar_groups <- function(month, calendar, include_pairs = FALSE) {
    groups <- c(list(all = month %in% calendar),
                setNames(lapply(calendar, function(t) month == t), calendar))
    if (include_pairs) {
        groups$jan_feb <- month %in% calendar[1:2]
        groups$mar_apr <- month %in% calendar[3:4]
    }
    c(groups, setNames(lapply(calendar, function(t) month %in% setdiff(calendar, t)),
                       paste0("without_", calendar)))
}

summarize_groups <- function(dataset, grades, event, groups) {
    result <- list()
    for (rule in names(grades)) {
        for (group in names(groups)) {
            take <- groups[[group]]
            result[[length(result) + 1L]] <- summarize_grade(
                dataset, rule, group, grades[[rule]][take], event[take])
        }
    }
    do.call(rbind, result)
}

paired_checks <- function(grades, event, groups) {
    result <- list()
    target <- grades$limited_targeted
    for (rule in c("limited_matched", "limited_ordinary", "limited_middle")) {
        compare <- grades[[rule]]
        for (group in names(groups)) {
            for (event_class in c(TRUE, FALSE)) {
                take <- groups[[group]] & event == event_class
                g <- target[take]
                h <- compare[take]
                lower <- g < 4L
                change <- g - h
                n_H_mismatch <- sum((g >= 4L) != (h >= 4L))
                n_ge5_mismatch <- sum((g >= 5L) != (h >= 5L))
                n_ge6_mismatch <- sum((g >= 6L) != (h >= 6L))
                if (n_H_mismatch != 0L || (rule != "limited_ordinary" &&
                    (n_ge5_mismatch != 0L || n_ge6_mismatch != 0L))) {
                    stop("Frozen paired grades do not retain their shared cutoffs")
                }
                lower_shift <- sum(change[lower]) / length(g)
                upper_shift <- sum(change[!lower]) / length(g)
                result[[length(result) + 1L]] <- data.frame(
                    rule = rule, group = group, class = if (event_class) "P" else "Q",
                    N = length(g), n_H_mismatch = n_H_mismatch,
                    n_ge5_mismatch = n_ge5_mismatch, n_ge6_mismatch = n_ge6_mismatch,
                    mean_shift = mean(change), lower_weighted_shift = lower_shift,
                    upper_weighted_shift = upper_shift,
                    moment_identity_error = mean(change) - lower_shift - upper_shift)
            }
        }
    }
    do.call(rbind, result)
}

write_aggregate <- function(data, filename) {
    write.table(data, file.path(out_folder, filename), row.names = FALSE,
                col.names = TRUE, quote = TRUE, sep = ",", na = "NA",
                dec = ".", qmethod = "double", fileEncoding = "ASCII", eol = "\n")
}

cat("Reading Indonesian archive (selected columns only)\n")
id_fields <- unique(c(direct_fields, limited_fields))
id <- read_fields(id_zip, id_member, c("Month", "class", id_fields), 82492L)
month <- trimws(id$Month)
event <- decode_binary(id$class)
all_months <- format(seq(as.Date("2019-01-01"), as.Date("2020-04-01"),
                         by = "month"), "%Y-%m")
if (anyNA(month) || !setequal(unique(month), all_months)) stop("Invalid month calendar")
fit_months <- sprintf("2019-%02d", 1:3)
valid_months <- sprintf("2019-%02d", 7:9)
test_months <- sprintf("2020-%02d", 1:4)
fit <- month %in% fit_months
valid <- month %in% valid_months
test <- month %in% test_months
if (!identical(c(sum(fit), sum(valid), sum(test)), c(11911L, 8636L, 37575L)) ||
    !identical(c(sum(event[fit]), sum(event[valid])), c(3230L, 2637L))) {
    stop("Frozen development sample size or event mapping mismatch")
}
full_adverse_share <- mean(event)
if (abs(full_adverse_share - 0.195) > 0.005) warning("Full-file adverse share differs from source")
values <- numeric_fields(id, id_fields)
direct_values <- orient(values[, direct_fields, drop = FALSE], direct_direction)
limited_values <- orient(values[, limited_fields, drop = FALSE], limited_direction)
training_checks <- rbind(
    train_audit("direct", direct_fields, direct_direction, direct_auc, rep(0.8, 6L),
                direct_cuts, values, event, fit, valid, test),
    train_audit("limited_fixed_count", limited_fields, limited_direction, limited_auc,
                rep(0.8, 6L), limited_fixed_cuts, values, event, fit, valid, test),
    train_audit("limited_selected_count", limited_fields, limited_direction, limited_auc,
                limited_selected_quantiles, limited_selected_cuts, values, event, fit, valid, test))
write_aggregate(training_checks, "training_audit.csv")
if (!all(training_checks$direction_agrees & training_checks$auc_agrees & training_checks$cut_agrees)) {
    warning("Training checks differ from frozen cut or AUC; see training_audit.csv")
}

cat("Reconstructing fixed flags and the six-field mean midrank\n")
scores <- rank_score(limited_values[fit, , drop = FALSE], limited_values)
grades <- list(direct = count_flags(direct_values, direct_cuts),
               limited_fixed_count = count_flags(limited_values, limited_fixed_cuts),
               limited_selected_count = count_flags(limited_values, limited_selected_cuts))
cut_audit <- list()
for (rule in names(rank_cuts)) {
    cuts <- rank_cuts[[rule]]
    grades[[rule]] <- rank_grade(scores, cuts)
    actual_cuts <- linear_quantile(scores[valid], 1 - rank_rates[[rule]])
    cut_audit[[rule]] <- data.frame(
        rule = rule, level = 1:6, rate = rank_rates[[rule]],
        cut_locked = cuts, cut_rebuilt = actual_cuts, cut_diff = actual_cuts - cuts,
        calibration_AUC = auc(scores[valid], event[valid]),
        near_cut_validation = vapply(cuts, function(cut) {
            as.integer(sum(abs(scores[valid] - cut) <= 4 * .Machine$double.eps))
        }, integer(1)),
        near_cut_test = vapply(cuts, function(cut) {
            as.integer(sum(abs(scores[test] - cut) <= 4 * .Machine$double.eps))
        }, integer(1)))
}
cut_audit <- do.call(rbind, cut_audit)
write_aggregate(cut_audit, "calibration_audit.csv")
if (max(abs(cut_audit$cut_diff)) > 1e-12) warning("Rebuilt score cut differs from lock")

test_groups <- calendar_groups(month, test_months, include_pairs = TRUE)
valid_groups <- calendar_groups(month, valid_months)
id_test <- summarize_groups("indonesia", grades, event, test_groups)
id_valid <- summarize_groups("indonesia", grades, event, valid_groups)
write_aggregate(id_valid, "calibration_counts_prices.csv")
write_aggregate(paired_checks(grades, event, test_groups), "paired_checks.csv")
write_aggregate(data.frame(dataset = "indonesia", split = c("all", "fit", "validation", "test"),
                           N = c(length(event), sum(fit), sum(valid), sum(test)),
                           adverse = c(sum(event), sum(event[fit]), sum(event[valid]), sum(event[test])),
                           adverse_share = c(full_adverse_share, mean(event[fit]),
                                             mean(event[valid]), mean(event[test]))),
                "indonesia_archive_audit.csv")

cat("Reading both cooperative archive members (selected columns only)\n")
co_result <- list()
co_audit <- list()
for (split in c("training", "test")) {
    expected <- if (split == "training") 64230L else 27529L
    co <- read_fields(co_zip, paste0(split, " set.csv"),
                      c(co_fields, "flaga_default"), expected)
    co_event <- decode_binary(co$flaga_default)
    if (split == "training" && sum(co_event) != 654L) {
        stop("Frozen cooperative training event count mismatch")
    }
    co_values <- numeric_fields(co, co_fields)
    co_grades <- lapply(co_cuts, function(cuts) count_cooperative(co_values, cuts))
    co_result[[split]] <- summarize_groups("cooperative", co_grades, co_event,
                                            list(all = rep(TRUE, expected)))
    co_audit[[split]] <- data.frame(split = split, feature = co_fields,
                                     N = expected, adverse = sum(co_event),
                                     missing = as.integer(colSums(!is.finite(co_values))))
}
write_aggregate(co_result$training, "cooperative_training_counts_prices.csv")
write_aggregate(do.call(rbind, co_audit), "cooperative_archive_audit.csv")

all_results <- rbind(id_test, co_result$test)
if (nrow(all_results) != 79L) stop("Unexpected aggregate test row count")
expected_header <- c("dataset", "rule", "group", paste0("P", 0:6), paste0("Q", 0:6),
                     "m", "p", "n", "q", "domain", "region", "lambda", "nu",
                     paste0("G", 1:4), "N_pp", "M_pp", "J_pp", "I_pp")
if (!identical(names(all_results), expected_header)) stop("Unexpected aggregate column names")
write_aggregate(all_results, "counts_prices.csv")
cat("Aggregate reconstruction completed; rows =", nrow(all_results), "\n")
print(sessionInfo())
