/**
 * Applicability and N/A presentation helpers for SmartXSense frontend.
 * 
 * Transforms technical backend HTTP 400 applicability errors into clean,
 * user-friendly N/A informational states without raw HTTP status codes or internal API wording.
 */

const APPLICABILITY_KEYWORDS = [
  'no eligible models',
  'no applicable forecasting model',
  'insufficient forecasting history',
  'eligible training observation criterion not met',
  'insufficient_history',
  'insufficient_seasonal_history',
  'insufficient_sequence_history',
  'fewer_than_two_components',
  'interleaved_panel',
  'no_hourly_lag_structure',
  'canonical hourly lag features',
  'unsuitable time-series structure',
  'requires at least',
  'minimum 10 required',
  'insufficient observations',
  'dataset has only',
  'too small for time-series split',
  'unique timestamps',
  'at least 3 are required',
  'no records found for the selected location',
  'no parseable date/time column',
  'zero numeric values',
  '0 observations',
  'zero observations',
  'timestamps could not be parsed',
  'preprocessing failed',
];

/**
 * Determine if an error message represents a known forecasting applicability / data suitability limitation.
 * Other genuine errors (HTTP 500, 404, 401, invalid input, etc.) return false.
 *
 * @param {string} errMessage
 * @returns {boolean}
 */
export function isApplicabilityNaError(errMessage) {
  if (!errMessage || typeof errMessage !== 'string') return false;
  const lower = errMessage.toLowerCase();
  return APPLICABILITY_KEYWORDS.some((kw) => lower.includes(kw));
}

/**
 * Parse structured details from an applicability error message.
 *
 * @param {string} errMessage - Raw error message (may contain "HTTP 400 — ...")
 * @param {number|null} filteredRows - Current location's filtered row count if known
 * @returns {object|null}
 */
/**
 * Parse structured details from an applicability error message.
 *
 * @param {string} errMessage - Raw error message (may contain "HTTP 400 — ...")
 * @param {object|number|null} context - Context object (e.g. geoMeta) or total row count
 * @returns {object|null}
 */
export function parseApplicabilityDetails(errMessage, context = null, selectedLocation = '') {
  if (!errMessage || !isApplicabilityNaError(errMessage)) {
    return null;
  }

  let trainObs = null;
  let minRequired = null;
  let specificModel = null;
  let reasonCode = null;
  const resolvedLocation =
    (selectedLocation && String(selectedLocation).trim()) ||
    (context && typeof context === 'object' && context.selected_location ? String(context.selected_location).trim() : '') ||
    '';

  if (context && typeof context === 'object' && context.reason_code) {
    reasonCode = String(context.reason_code).toUpperCase().trim();
  }

  const isAutoSelect =
    errMessage.toLowerCase().includes('no eligible models') ||
    errMessage.toLowerCase().includes('for comparison') ||
    errMessage.toLowerCase().includes('no applicable forecasting model for the selected location');

  if (!isAutoSelect) {
    const modelMatch = errMessage.match(/Model\s+'([^']+)'\s+is not applicable/i);
    if (modelMatch) {
      specificModel = modelMatch[1].trim();
    }
    if (!reasonCode) {
      const codeMatch = errMessage.match(/\[([A-Z_]+)\]/);
      if (codeMatch) {
        reasonCode = codeMatch[1].toUpperCase();
      } else if (/interleaved multi-entity panel/i.test(errMessage)) {
        reasonCode = 'INTERLEAVED_PANEL';
      }
    }
  }

  // 1. Usable training observations extraction strictly adhering to Priority 1-5:

  // Priority 1: explicit API training_observations
  if (context && typeof context === 'object') {
    if (typeof context.training_observations === 'number') {
      trainObs = context.training_observations;
    } else if (typeof context.trainingObservations === 'number') {
      trainObs = context.trainingObservations;
    }
  }

  // Priority 2: explicit API training_rows
  if (trainObs == null && context && typeof context === 'object') {
    if (typeof context.training_rows === 'number') {
      trainObs = context.training_rows;
    } else if (typeof context.trainingRows === 'number') {
      trainObs = context.trainingRows;
    }
  }

  // Priority 3: canonical split metadata
  if (trainObs == null && context && typeof context === 'object') {
    const splitMeta = context.split_metadata || context.canonical_split || context.splitMetadata || context.canonicalSplit;
    if (splitMeta && typeof splitMeta === 'object') {
      const splitVal = splitMeta.training ?? splitMeta.train ?? splitMeta.training_observations ?? splitMeta.training_rows;
      if (typeof splitVal === 'number') {
        trainObs = splitVal;
      }
    }
  }

  // Priority 4: explicit count in backend message
  if (trainObs == null && typeof errMessage === 'string') {
    const trainMatch =
      errMessage.match(/(\d+)\s+usable training observations? available/i) ||
      errMessage.match(/(\d+)\s+usable training observations?/i) ||
      errMessage.match(/(?:dataset\s+has\s+only|has\s+only)\s+(\d+)\s+observations?/i) ||
      errMessage.match(/(\d+)\s+observations?;\s*minimum/i);
    if (trainMatch) {
      trainObs = parseInt(trainMatch[1], 10);
    }
  }

  // Detect explicit zero observations or unparseable timestamps
  const hasExplicitZero =
    (context && typeof context === 'object' && (context.training_observations === 0 || context.training_rows === 0 || context.trainingObservations === 0 || context.trainingRows === 0)) ||
    trainObs === 0 ||
    /(?:has only 0 observations|dataset has only 0|0 valid observations|zero valid observations|zero observations|contains zero numeric values|no parseable (?:date|time)|timestamps? could not be parsed)/i.test(errMessage);

  // Priority 5: canonical split calculation only as a fallback (70% chronological split)
  // NEVER use filtered_rows or total_records directly as training observations!
  // NEVER compute estimated observations when backend explicitly reported zero valid observations or unparseable timestamps!
  if (trainObs == null && !hasExplicitZero) {
    let totalRecords = null;
    if (context && typeof context === 'object') {
      if (typeof context.filtered_rows === 'number') {
        totalRecords = context.filtered_rows;
      } else if (typeof context.total_records === 'number') {
        totalRecords = context.total_records;
      } else if (typeof context.totalRows === 'number') {
        totalRecords = context.totalRows;
      }
    } else if (typeof context === 'number' && context > 0) {
      totalRecords = context;
    }

    if (totalRecords != null && totalRecords > 0) {
      trainObs = Math.floor(totalRecords * 0.70);
    }
  }

  // If explicit zero was reported but trainObs was not extracted, set trainObs to 0
  if (hasExplicitZero && trainObs == null) {
    trainObs = 0;
  }

  // Fallback pattern matching on sequence lookback history if still null
  if (trainObs == null && typeof errMessage === 'string') {
    const gotMatch =
      errMessage.match(/got\s+(\d+)\s*(?:rows|training observations|\))/i) ||
      errMessage.match(/\(got\s+(\d+)\)/i) ||
      errMessage.match(/got\s+(\d+)/i);
    if (gotMatch) {
      trainObs = parseInt(gotMatch[1], 10);
    }
  }

  // 2. Minimum required observations extraction
  if (context && typeof context === 'object' && typeof context.minimum_required === 'number') {
    minRequired = context.minimum_required;
  }
  if (minRequired === null) {
    const minMatch = errMessage.match(/minimum\s+(\d+)\s+required/i) ||
                     errMessage.match(/at least\s+(\d+)\s+(?:training\s+)?observations?/i) ||
                     errMessage.match(/requires >\s*(\d+)/i);
    if (minMatch) {
      minRequired = parseInt(minMatch[1], 10);
    }
  }

  const splitMatch = errMessage.match(/(?:has only|has)\s+(\d+)\s+unique timestamps?;\s*at least\s+(\d+)\s+are required/i);
  if (splitMatch) {
    if (trainObs === null) trainObs = parseInt(splitMatch[1], 10);
    if (minRequired === null) minRequired = parseInt(splitMatch[2], 10);
  }

  // Build user-friendly criterion string
  let criterion = '';
  let exactCriterion = '';
  if (splitMatch) {
    criterion = `Available data has only ${splitMatch[1]} unique timestamp(s); minimum ${splitMatch[2]} required for chronological splitting.`;
    exactCriterion = `Selected scope has only ${splitMatch[1]} unique timestamp(s); minimum ${splitMatch[2]} required for chronological splitting.`;
  } else if (/(?:no parseable (?:date|time)|timestamps? could not be parsed)/i.test(errMessage)) {
    criterion = 'Dataset date/time column could not be parsed or contains no valid timestamps.';
    exactCriterion = criterion;
  } else if (hasExplicitZero && trainObs === 0) {
    const reasonMatch = errMessage.match(/Reason:\s*([^.]+)/i);
    const specificReason = reasonMatch ? ` (${reasonMatch[1].trim()})` : '';
    criterion = `0 usable training observations available; minimum model requirements are not met.${specificReason}`;
    exactCriterion = minRequired !== null
      ? `0 usable training observations available; minimum ${minRequired} required.${specificReason}`
      : criterion;
  } else if (isAutoSelect) {
    if (trainObs !== null) {
      criterion = `${trainObs} usable training observations available; minimum model requirements are not met.`;
      exactCriterion = minRequired !== null
        ? `${trainObs} usable training observations available; minimum ${minRequired} required.`
        : criterion;
    } else {
      criterion = 'Available training history does not satisfy the minimum requirements of the applicable models.';
      exactCriterion = criterion;
    }
  } else {
    // Specific model selection
    const modelUpper = (specificModel || '').toUpperCase().replace(/_/g, ' ');
    if (reasonCode === 'INTERLEAVED_PANEL') {
      const subject = resolvedLocation ? 'The selected city' : 'This dataset';
      const hint = resolvedLocation
        ? 'Please select a specific product or use another suitable forecasting model.'
        : 'Please filter to a single entity/product or use another suitable forecasting model.';
      exactCriterion = `${subject} contains multiple interleaved products or categories. ${modelUpper || 'This model'} requires a single continuous time series. ${hint}`;
      criterion = exactCriterion;
    } else if (reasonCode === 'NO_HOURLY_LAG_STRUCTURE') {
      exactCriterion = 'Requires hourly data, lag_24 feature, lag_168 feature, and continuous hourly observations for piecewise trend detrending.';
      criterion = exactCriterion;
    } else if (trainObs !== null && minRequired !== null) {
      exactCriterion = `${trainObs} usable training observations available; minimum ${minRequired} required.`;
      criterion = exactCriterion;
    } else if (trainObs !== null) {
      exactCriterion = `${trainObs} usable training observations available; minimum model requirements are not met.`;
      criterion = exactCriterion;
    } else {
      criterion = 'Available training history does not satisfy the minimum requirements of the applicable models.';
      exactCriterion = criterion;
    }
  }

  const explanation =
    reasonCode === 'INTERLEAVED_PANEL' && !isAutoSelect
      ? (criterion)
      : reasonCode === 'NO_HOURLY_LAG_STRUCTURE' && !isAutoSelect
        ? criterion
        : 'Forecasting cannot be performed for the selected location because the available training history does not satisfy the minimum requirements of the applicable models.';

  return {
    isApplicabilityNa: true,
    title: 'Auto Select: N/A — No Applicable Forecasting Model',
    header: 'Auto Select: N/A — No Applicable Forecasting Model',
    criterion,
    exactCriterion,
    explanation,
    trainObservations: trainObs,
    training_observations: trainObs,
    minimumRequired: minRequired,
    specificModel,
    reasonCode,
    selectedLocation: resolvedLocation || null,
  };
}

/**
 * Build a structured applicability notice for ARIMA / SARIMA selection states.
 *
 * Cases:
 * - 'all_locations': All Geographic Locations is selected on a multi-location Retail dataset.
 * - 'insufficient': Specific city/dataset has fewer than required observations (dynamic count).
 * - 'interleaved': Interleaved multi-entity panel (e.g., product_id / category).
 * - 'available': All model applicability requirements satisfied.
 */
export function buildUnivariateNotice({ kind, model, selectedCity = '', availableObs = null, requiredObs = null, rawReason = null }) {
  const modelLabel = String(model || 'arima').toUpperCase();
  if (kind === 'no_hourly_lag_structure') {
    return {
      variant: 'warning',
      kind,
      model: String(model || 'trend_xgboost').toLowerCase(),
      reasonCode: 'NO_HOURLY_LAG_STRUCTURE',
      title: 'Trend XGBoost Not Applicable',
      message: 'This dataset does not provide the hourly structure required for Trend XGBoost piecewise trend detrending. Choose a compatible hourly dataset or select another forecasting model such as XGBoost, Random Forest, or Hybrid.',
      requirements: [
        'Hourly data',
        'lag_24 feature',
        'lag_168 feature',
        'Continuous hourly observations',
      ],
      rawReason: rawReason || null,
      selectedCity: selectedCity || null,
      availableObs,
      requiredObs: null,
    };
  }
  if (kind === 'checking') {
    return {
      variant: 'info',
      kind,
      model: String(model || 'arima').toLowerCase(),
      title: `Checking ${modelLabel} Applicability`,
      message: selectedCity
        ? `Checking whether ${selectedCity} meets ${modelLabel} applicability requirements...`
        : `Checking ${modelLabel} applicability requirements...`,
      selectedCity: selectedCity || null,
      availableObs: null,
      requiredObs: null,
    };
  }
  if (kind === 'all_locations') {
    return {
      variant: 'info',
      kind,
      model: String(model || 'arima').toLowerCase(),
      title: `${modelLabel} Requires a Specific Location`,
      message: `All Geographic Locations is currently selected. ${modelLabel} requires a single continuous time series. Please select a specific city from the Geographic Location dropdown to check model availability.`,
      selectedCity: null,
      availableObs: null,
      requiredObs: null,
    };
  }
  if (kind === 'interleaved') {
    return {
      variant: 'warning',
      kind,
      model: String(model || 'arima').toLowerCase(),
      title: `${modelLabel} Not Applicable`,
      message: `${selectedCity ? 'The selected city' : 'This dataset'} contains multiple interleaved products or categories. ${modelLabel} requires a single continuous time series. Please select a specific product or use another suitable forecasting model.`,
      selectedCity: selectedCity || null,
      availableObs,
      requiredObs: null,
    };
  }
  if (kind === 'insufficient') {
    const reqText = requiredObs != null ? requiredObs : (String(model || '').toLowerCase() === 'sarima' ? 35 : 30);
    return {
      variant: 'warning',
      kind,
      model: String(model || 'arima').toLowerCase(),
      title: `${modelLabel} Requirements Not Met`,
      message: `Please select a city with at least ${reqText} usable training observations.`,
      selectedCity: selectedCity || null,
      availableObs,
      requiredObs: reqText,
    };
  }
  if (kind === 'available') {
    return {
      variant: 'success',
      kind,
      model: String(model || 'arima').toLowerCase(),
      title: `${modelLabel} Available`,
      message: 'The selected data meets the model applicability requirements. You can now run the forecast.',
      selectedCity: selectedCity || null,
      availableObs,
      requiredObs,
    };
  }
  return null;
}

/**
 * Format any general error message for user-facing display.
 * If the message represents a known applicability limitation, strips technical HTTP status
 * codes and returns a clean N/A description. Unrelated errors remain untouched.
 *
 * @param {string} errMessage
 * @param {object|number|null} context
 * @param {string} selectedLocation
 * @returns {string}
 */
export function formatUserFacingError(errMessage, context = null, selectedLocation = '') {
  if (!errMessage || typeof errMessage !== 'string') return '';
  if (!isApplicabilityNaError(errMessage)) {
    return errMessage;
  }

  const details = parseApplicabilityDetails(errMessage, context, selectedLocation);
  if (!details) return errMessage;

  if (details.specificModel) {
    if (details.reasonCode === 'INTERLEAVED_PANEL') {
      const modelLabel = details.specificModel.toUpperCase().replace(/_/g, ' ');
      return `${modelLabel} Not Applicable — ${details.exactCriterion}`;
    }
    if (details.reasonCode === 'NO_HOURLY_LAG_STRUCTURE') {
      return `Trend XGBoost Not Applicable — ${details.exactCriterion}`;
    }
    const formattedModel = details.specificModel
      .replace(/_/g, ' ')
      .replace(/\b\w/g, (c) => c.toUpperCase());
    const crit = details.exactCriterion || details.criterion;
    return `N/A — Model '${formattedModel}' is not applicable for this location: ${crit}`;
  }

  return `Auto Select: N/A — No Applicable Forecasting Model. ${details.criterion}`;
}
