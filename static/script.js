async function analyzeTransaction() {

    const button = document.getElementById("analyzeBtn");
    const loading = document.getElementById("loading");

    button.disabled = true;
    loading.style.display = "block";

    try {

        const data = {
            TX_AMOUNT: Number(document.getElementById("TX_AMOUNT").value),
            CUSTOMER_PREV_TX_COUNT: Number(document.getElementById("CUSTOMER_PREV_TX_COUNT").value),
            PREVIOUS_AMOUNT: Number(document.getElementById("PREVIOUS_AMOUNT").value),
            CUSTOMER_PREV_AVG_AMOUNT: Number(document.getElementById("CUSTOMER_PREV_AVG_AMOUNT").value),
            AMOUNT_VS_CUSTOMER_AVG: Number(document.getElementById("AMOUNT_VS_CUSTOMER_AVG").value),
            CUSTOMER_PREV_24H_TX: Number(document.getElementById("CUSTOMER_PREV_24H_TX").value),
            HOUR: Number(document.getElementById("HOUR").value),
            DAY_OF_WEEK: Number(document.getElementById("DAY_OF_WEEK").value),
            TX_DURING_NIGHT: Number(document.getElementById("TX_DURING_NIGHT").value),
            TERMINAL_PREV_TX_COUNT: Number(document.getElementById("TERMINAL_PREV_TX_COUNT").value),
            TERMINAL_PREV_FRAUD_COUNT: Number(document.getElementById("TERMINAL_PREV_FRAUD_COUNT").value),
            TERMINAL_PREV_FRAUD_RATE: Number(document.getElementById("TERMINAL_PREV_FRAUD_RATE").value)
        };


        const response = await fetch("/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(data)

        });


        const result = await response.json();


        if (!response.ok) {

            throw new Error(
                result.error || "Prediction failed"
            );

        }


        // ============================================================
        // RISK SCORE
        // ============================================================

        document.getElementById("riskScore").textContent =
            Number(result.risk_score).toFixed(2);


        // ============================================================
        // RISK LEVEL
        // ============================================================

        const riskLevel =
            document.getElementById("riskLevel");

        riskLevel.textContent =
            result.risk_level + " RISK";


        riskLevel.className = "risk-label";


        const score =
            document.getElementById("riskScore");

        score.className = "risk-score";


        // ============================================================
        // APPLY RISK COLORS
        // ============================================================

        if (result.risk_level === "HIGH") {

            riskLevel.classList.add("label-high");
            score.classList.add("risk-high");

        }
        else if (result.risk_level === "MEDIUM") {

            riskLevel.classList.add("label-medium");
            score.classList.add("risk-medium");

        }
        else {

            riskLevel.classList.add("label-low");
            score.classList.add("risk-low");

        }


        // ============================================================
        // RISK REASONS
        // ============================================================

        const reasonsList =
            document.getElementById("riskReasons");

        reasonsList.innerHTML = "";


        if (
            result.risk_reasons &&
            result.risk_reasons.length > 0
        ) {

            result.risk_reasons.forEach(function(reason) {

                const li =
                    document.createElement("li");

                li.textContent = reason;

                reasonsList.appendChild(li);

            });

        }
        else {

            const li =
                document.createElement("li");

            li.textContent =
                "No significant risk indicators detected.";

            reasonsList.appendChild(li);

        }


        // ============================================================
        // AI INVESTIGATION
        // ============================================================

        const investigationSummary =
            document.getElementById(
                "investigationSummary"
            );


        if (investigationSummary) {

            investigationSummary.textContent =
                result.investigation_summary ||
                "No investigation summary available.";

        }


        // ============================================================
        // RECOMMENDED ACTION
        // ============================================================

        const recommendedAction =
            document.getElementById(
                "recommendedAction"
            );


        if (recommendedAction) {

            recommendedAction.textContent =
                result.recommended_action ||
                "No recommendation available.";

        }


        // ============================================================
        // AI INVESTIGATION BADGE
        // ============================================================

        const investigationBadge =
            document.getElementById(
                "investigationBadge"
            );


        if (investigationBadge) {

            investigationBadge.textContent =
                result.risk_level + " RISK";


            if (result.risk_level === "HIGH") {

                investigationBadge.style.background =
                    "#fdecec";

                investigationBadge.style.color =
                    "#c62828";

            }
            else if (result.risk_level === "MEDIUM") {

                investigationBadge.style.background =
                    "#fff5df";

                investigationBadge.style.color =
                    "#b26a00";

            }
            else {

                investigationBadge.style.background =
                    "#eaf7ee";

                investigationBadge.style.color =
                    "#2e7d32";

            }

        }

    }
    catch (error) {

        alert(
            "Prediction failed: " +
            error.message
        );

    }
    finally {

        button.disabled = false;
        loading.style.display = "none";

    }

}