import express, { Request, Response } from "express";
import crypto from "node:crypto";

const app = express();

app.use(express.json({ limit: "50mb" }));

/* ============================================================
   TYPES
   ============================================================ */

type Evaluation = {
  createdAt: string;
  artifactDigest: string;
  datasetDigest: string;
  schemaDigest: string;
  accuracy: number;
  latencyMs: number;
  sizeBytes: number;
  slices: Record<string, number>;
};

type ModelVersion = {
  version: string;
  artifactDigest: string;
  tags: Record<string, unknown>;
  evaluation?: Evaluation;
};

type Policy = {
  datasetDigest: string;
  schemaDigest: string;
  maxAgeSeconds: number;
  accuracyFloor: number;
  requiredSlices: Record<string, number>;
  maxLatencyMs: number;
  maxSizeBytes: number;
  minImprovement: number;
};

type FailedGates = Record<string, string[]>;

type PromoteResponse = {
  action: "promote" | "retain" | "block";
  championVersion: string;
  selectedVersion: string | null;
  eligibleVersions: string[];
  failedGates: FailedGates;
  aliasMutation: {
    alias: "champion";
    version: string;
  } | null;
  evidence: Evaluation | null;
};

/* ============================================================
   STATE
   ============================================================ */

type StoredRun = {
  fingerprint: string;
  response: PromoteResponse;
};

const runs =
  new Map<string, StoredRun>();

/*
 * The current champion alias is also kept in memory.
 *
 * It starts from the championVersion supplied by the request.
 * Once a promotion happens, the alias is changed.
 */
let championAlias: string | null = null;

/* ============================================================
   UTF-8 SORT
   ============================================================ */

function compareUtf8(
  a: string,
  b: string
): number {
  return Buffer.compare(
    Buffer.from(a, "utf8"),
    Buffer.from(b, "utf8")
  );
}

/* ============================================================
   SHA-256
   ============================================================ */

function sha256(
  value: string
): string {
  return crypto
    .createHash("sha256")
    .update(
      Buffer.from(value, "utf8")
    )
    .digest("hex");
}

/* ============================================================
   SORT / UNIQUE CODES
   ============================================================ */

function sortCodes(
  values: Iterable<string>
): string[] {
  return [
    ...new Set(values)
  ].sort(compareUtf8);
}

/* ============================================================
   SAFE INTEGER
   ============================================================ */

function isSafeNonNegativeInteger(
  value: unknown
): value is number {
  return (
    typeof value === "number" &&
    Number.isSafeInteger(value) &&
    value >= 0
  );
}

/* ============================================================
   POSITIVE SAFE INTEGER STRING
   ============================================================ */

function validVersionId(
  value: unknown
): value is string {
  if (
    typeof value !== "string"
  ) {
    return false;
  }

  if (
    !/^[1-9][0-9]*$/.test(value)
  ) {
    return false;
  }

  const numeric =
    Number(value);

  return (
    Number.isSafeInteger(numeric) &&
    numeric > 0 &&
    String(numeric) === value
  );
}

/* ============================================================
   TIMESTAMP
   ============================================================ */

type ParsedTimestamp = {
  ms: number;
  normalized: string;
};

function parseTimestamp(
  value: unknown
): ParsedTimestamp | null {
  if (
    typeof value !== "string"
  ) {
    return null;
  }

  const match = value.match(
    /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,3}))?(Z|[+-]\d{2}:\d{2})$/
  );

  if (!match) {
    return null;
  }

  const [
    ,
    yearText,
    monthText,
    dayText,
    hourText,
    minuteText,
    secondText,
    fractionText,
    zone
  ] = match;

  const year =
    Number(yearText);

  const month =
    Number(monthText);

  const day =
    Number(dayText);

  const hour =
    Number(hourText);

  const minute =
    Number(minuteText);

  const second =
    Number(secondText);

  if (
    month < 1 ||
    month > 12 ||
    day < 1 ||
    day > 31 ||
    hour < 0 ||
    hour > 23 ||
    minute < 0 ||
    minute > 59 ||
    second < 0 ||
    second > 59
  ) {
    return null;
  }

  const checkDate =
    new Date(
      Date.UTC(
        year,
        month - 1,
        day
      )
    );

  if (
    checkDate.getUTCFullYear() !== year ||
    checkDate.getUTCMonth() !== month - 1 ||
    checkDate.getUTCDate() !== day
  ) {
    return null;
  }

  let offsetMinutes = 0;

  if (zone !== "Z") {
    const sign =
      zone[0] === "+"
        ? 1
        : -1;

    const offsetHour =
      Number(zone.slice(1, 3));

    const offsetMinute =
      Number(zone.slice(4, 6));

    if (
      offsetHour > 14 ||
      offsetMinute > 59 ||
      (
        offsetHour === 14 &&
        offsetMinute !== 0
      )
    ) {
      return null;
    }

    offsetMinutes =
      sign *
      (
        offsetHour * 60 +
        offsetMinute
      );
  }

  let milliseconds = 0;

  if (fractionText) {
    milliseconds =
      Number(
        fractionText.padEnd(3, "0")
      );
  }

  const utcMs =
    Date.UTC(
      year,
      month - 1,
      day,
      hour,
      minute,
      second,
      milliseconds
    ) -
    offsetMinutes * 60 * 1000;

  const date =
    new Date(utcMs);

  if (
    Number.isNaN(
      date.getTime()
    )
  ) {
    return null;
  }

  return {
    ms: utcMs,
    normalized:
      date.toISOString()
  };
}

/* ============================================================
   FINITE NUMBER
   ============================================================ */

function isFiniteNumber(
  value: unknown
): value is number {
  return (
    typeof value === "number" &&
    Number.isFinite(value)
  );
}

/* ============================================================
   RANGE [0, 1]
   ============================================================ */

function isUnitInterval(
  value: unknown
): value is number {
  return (
    isFiniteNumber(value) &&
    value >= 0 &&
    value <= 1
  );
}

/* ============================================================
   POLICY VALIDATION
   ============================================================ */

function validatePolicy(
  value: unknown
): value is Policy {
  if (
    value === null ||
    typeof value !== "object" ||
    Array.isArray(value)
  ) {
    return false;
  }

  const p =
    value as Record<string, unknown>;

  if (
    typeof p.datasetDigest !== "string" ||
    p.datasetDigest.length === 0 ||
    typeof p.schemaDigest !== "string" ||
    p.schemaDigest.length === 0
  ) {
    return false;
  }

  if (
    !isSafeNonNegativeInteger(
      p.maxAgeSeconds
    )
  ) {
    return false;
  }

  if (
    !isUnitInterval(
      p.accuracyFloor
    )
  ) {
    return false;
  }

  if (
    !isFiniteNumber(
      p.maxLatencyMs
    ) ||
    p.maxLatencyMs < 0
  ) {
    return false;
  }

  if (
    !isSafeNonNegativeInteger(
      p.maxSizeBytes
    )
  ) {
    return false;
  }

  if (
    !isUnitInterval(
      p.minImprovement
    )
  ) {
    return false;
  }

  if (
    p.requiredSlices === null ||
    typeof p.requiredSlices !== "object" ||
    Array.isArray(
      p.requiredSlices
    )
  ) {
    return false;
  }

  for (
    const [
      name,
      floor
    ] of Object.entries(
      p.requiredSlices
    )
  ) {
    if (
      name.length === 0 ||
      !isUnitInterval(floor)
    ) {
      return false;
    }
  }

  return true;
}

/* ============================================================
   EVALUATION VALIDATION
   ============================================================ */

function validateEvaluationShape(
  value: unknown
): value is Evaluation {
  if (
    value === null ||
    typeof value !== "object" ||
    Array.isArray(value)
  ) {
    return false;
  }

  const e =
    value as Record<string, unknown>;

  if (
    typeof e.createdAt !== "string" ||
    typeof e.artifactDigest !== "string" ||
    typeof e.datasetDigest !== "string" ||
    typeof e.schemaDigest !== "string"
  ) {
    return false;
  }

  if (
    !isFiniteNumber(e.accuracy) ||
    !isFiniteNumber(e.latencyMs) ||
    !isSafeNonNegativeInteger(
      e.sizeBytes
    )
  ) {
    return false;
  }

  if (
    e.slices === null ||
    typeof e.slices !== "object" ||
    Array.isArray(e.slices)
  ) {
    return false;
  }

  return true;
}

/* ============================================================
   VERSION SHAPE
   ============================================================ */

function validateVersionShape(
  value: unknown
): boolean {
  if (
    value === null ||
    typeof value !== "object" ||
    Array.isArray(value)
  ) {
    return false;
  }

  const v =
    value as Record<string, unknown>;

  if (
    !validVersionId(v.version)
  ) {
    return false;
  }

  if (
    typeof v.artifactDigest !== "string"
  ) {
    return false;
  }

  if (
    v.tags === null ||
    typeof v.tags !== "object" ||
    Array.isArray(v.tags)
  ) {
    return false;
  }

  if (
    v.evaluation !== undefined &&
    !validateEvaluationShape(
      v.evaluation
    )
  ) {
    return false;
  }

  return true;
}

/* ============================================================
   GATE CHECK
   ============================================================ */

function evaluateVersion(
  version: ModelVersion,
  policy: Policy,
  asOfMs: number
): string[] {
  const failures =
    new Set<string>();

  const evaluation =
    version.evaluation;

  if (!evaluation) {
    failures.add(
      "MISSING_EVALUATION"
    );

    return sortCodes(failures);
  }

  /*
   * Numeric validation
   */

  if (
    !isFiniteNumber(
      evaluation.accuracy
    ) ||
    !isFiniteNumber(
      evaluation.latencyMs
    ) ||
    !isSafeNonNegativeInteger(
      evaluation.sizeBytes
    )
  ) {
    failures.add(
      "NON_FINITE"
    );
  }

  if (
    isFiniteNumber(
      evaluation.accuracy
    ) &&
    (
      evaluation.accuracy < 0 ||
      evaluation.accuracy > 1
    )
  ) {
    failures.add(
      "METRIC_RANGE"
    );
  }

  /*
   * Timestamp
   */

  const created =
    parseTimestamp(
      evaluation.createdAt
    );

  if (!created) {
    failures.add(
      "INVALID_TIMESTAMP"
    );
  } else {
    if (
      created.ms >
      asOfMs
    ) {
      failures.add(
        "FUTURE_EVALUATION"
      );
    }

    const minimumAge =
      asOfMs -
      policy.maxAgeSeconds *
        1000;

    if (
      created.ms <
      minimumAge
    ) {
      failures.add(
        "STALE_EVALUATION"
      );
    }
  }

  /*
   * Artifact binding
   */

  if (
    evaluation.artifactDigest !==
    version.artifactDigest
  ) {
    failures.add(
      "ARTIFACT_MISMATCH"
    );
  }

  /*
   * Dataset/schema lineage
   */

  if (
    evaluation.datasetDigest !==
    policy.datasetDigest
  ) {
    failures.add(
      "DATASET_MISMATCH"
    );
  }

  if (
    evaluation.schemaDigest !==
    policy.schemaDigest
  ) {
    failures.add(
      "SCHEMA_MISMATCH"
    );
  }

  /*
   * Aggregate gates
   */

  if (
    isFiniteNumber(
      evaluation.accuracy
    ) &&
    evaluation.accuracy >= 0 &&
    evaluation.accuracy <= 1 &&
    evaluation.accuracy <
      policy.accuracyFloor
  ) {
    failures.add(
      "ACCURACY_FLOOR"
    );
  }

  if (
    isFiniteNumber(
      evaluation.latencyMs
    ) &&
    evaluation.latencyMs >= 0 &&
    evaluation.latencyMs >
      policy.maxLatencyMs
  ) {
    failures.add(
      "LATENCY_LIMIT"
    );
  }

  if (
    isSafeNonNegativeInteger(
      evaluation.sizeBytes
    ) &&
    evaluation.sizeBytes >
      policy.maxSizeBytes
  ) {
    failures.add(
      "SIZE_LIMIT"
    );
  }

  /*
   * Required slices
   */

  const slices =
    evaluation.slices;

  for (
    const [
      name,
      floor
    ] of Object.entries(
      policy.requiredSlices
    )
  ) {
    if (
      !Object.prototype.hasOwnProperty.call(
        slices,
        name
      )
    ) {
      failures.add(
        `MISSING_SLICE:${name}`
      );
      continue;
    }

    const value =
      slices[name];

    if (
      !isFiniteNumber(value) ||
      value < 0 ||
      value > 1
    ) {
      failures.add(
        `SLICE_RANGE:${name}`
      );
      continue;
    }

    if (
      value < floor
    ) {
      failures.add(
        `SLICE_FLOOR:${name}`
      );
    }
  }

  return sortCodes(failures);
}

/* ============================================================
   NUMERIC VERSION COMPARISON
   ============================================================ */

function compareVersionNumber(
  a: string,
  b: string
): number {
  const na = Number(a);
  const nb = Number(b);

  if (na < nb) return -1;
  if (na > nb) return 1;

  return 0;
}

/* ============================================================
   VERSION RANKING
   ============================================================ */

function compareEligibleVersions(
  a: ModelVersion,
  b: ModelVersion
): number {
  const ea =
    a.evaluation!;

  const eb =
    b.evaluation!;

  /*
   * Accuracy descending
   */

  if (
    ea.accuracy !==
    eb.accuracy
  ) {
    return (
      eb.accuracy -
      ea.accuracy
    );
  }

  /*
   * Latency ascending
   */

  if (
    ea.latencyMs !==
    eb.latencyMs
  ) {
    return (
      ea.latencyMs -
      eb.latencyMs
    );
  }

  /*
   * Size ascending
   */

  if (
    ea.sizeBytes !==
    eb.sizeBytes
  ) {
    return (
      ea.sizeBytes -
      eb.sizeBytes
    );
  }

  /*
   * Version numeric ascending
   */

  return compareVersionNumber(
    a.version,
    b.version
  );
}

/* ============================================================
   ROUND TO 12 DECIMAL PLACES
   ============================================================ */

function round12(
  value: number
): number {
  return Number(
    value.toFixed(12)
  );
}

/* ============================================================
   FINGERPRINT
   ============================================================ */

function fingerprint(
  value: unknown
): string {
  return sha256(
    JSON.stringify(value)
  );
}

/* ============================================================
   PROCESS PROMOTION
   ============================================================ */

function processPromotion(
  body: Record<string, unknown>
): PromoteResponse {
  const basicFailures =
    new Set<string>();

  const asOf =
    body.asOf;

  const championVersion =
  body.championVersion as string;

  const policyValue =
    body.policy;

  const versionsValue =
    body.versions;

  /*
   * Required top-level values.
   */

  if (
    typeof asOf !== "string" ||
    !parseTimestamp(asOf)
  ) {
    basicFailures.add(
      "INVALID_POLICY"
    );
  }

  if (
    typeof championVersion !== "string"
  ) {
    basicFailures.add(
      "INVALID_POLICY"
    );
  }

  if (
    !Array.isArray(
      versionsValue
    )
  ) {
    basicFailures.add(
      "INVALID_POLICY"
    );
  }

  if (
    !validatePolicy(
      policyValue
    )
  ) {
    basicFailures.add(
      "INVALID_POLICY"
    );
  }

  /*
   * The top-level malformed request itself is handled
   * separately by the endpoint. This function deals
   * with promotion-specific gates.
   */

  if (
    basicFailures.size > 0
  ) {
    return {
      action: "block",
      championVersion:
        typeof championVersion === "string"
          ? championVersion
          : "",
      selectedVersion: null,
      eligibleVersions: [],
      failedGates: {},
      aliasMutation: null,
      evidence: null
    };
  }

  const asOfParsed =
    parseTimestamp(
      asOf
    )!;

  const policy =
    policyValue as Policy;

  const rawVersions =
    versionsValue as unknown[];

  const failedGates:
    FailedGates = {};

  /*
   * IMPORTANT:
   *
   * Reject every duplicate or noncanonical version
   * before constructing lookup maps.
   */

  const versionIds =
    new Set<string>();

  const validVersions:
    ModelVersion[] = [];

  let malformedVersion =
    false;

  for (
    const raw of rawVersions
  ) {
    if (
      !validateVersionShape(raw)
    ) {
      malformedVersion = true;

      /*
       * We cannot safely assign a version-keyed gate
       * if the version itself is malformed.
       */
      continue;
    }

    const version =
      raw as ModelVersion;

    if (
      versionIds.has(
        version.version
      )
    ) {
      failedGates[
        version.version
      ] = sortCodes([
        ...(failedGates[
          version.version
        ] ?? []),
        "DUPLICATE_VERSION"
      ]);

      continue;
    }

    versionIds.add(
      version.version
    );

    validVersions.push(
      version
    );
  }

  if (malformedVersion) {
    /*
     * INVALID_VERSION is represented under a synthetic
     * key because the supplied version cannot safely
     * identify itself.
     */
    failedGates[""] =
      sortCodes([
        ...(failedGates[""] ?? []),
        "INVALID_VERSION"
      ]);
  }

  /*
   * Check champion exists.
   */

  const champion =
    validVersions.find(
      v =>
        v.version ===
        championVersion
    );

  /*
   * Evaluate all valid versions.
   */

  const eligible:
    ModelVersion[] = [];

  for (
    const version of
    validVersions
  ) {
    const failures =
      evaluateVersion(
        version,
        policy,
        asOfParsed.ms
      );

    if (
      failures.length > 0
    ) {
      failedGates[
        version.version
      ] = failures;
    } else {
      eligible.push(
        version
      );
    }
  }

  /*
   * Rank eligible versions.
   */

  eligible.sort(
    compareEligibleVersions
  );

  const eligibleVersions =
    eligible.map(
      v => v.version
    );

  /*
   * Champion evidence must be valid.
   */

  if (
    !champion ||
    failedGates[
      champion.version
    ]?.length
  ) {
    return {
      action: "block",
      championVersion,
      selectedVersion: null,
      eligibleVersions,
      failedGates:
        sortFailedGates(
          failedGates
        ),
      aliasMutation: null,
      evidence: null
    };
  }

  /*
   * Champion is valid.
   */

  const championEvaluation =
    champion.evaluation!;

  /*
   * Find best eligible challenger.
   *
   * Champion itself may be included in eligibleVersions.
   */

  const challenger =
    eligible
      .filter(
        v =>
          v.version !==
          champion.version
      )[0];

  /*
   * No challenger.
   */

  if (!challenger) {
    return {
      action: "retain",
      championVersion,
      selectedVersion:
        champion.version,
      eligibleVersions,
      failedGates:
        sortFailedGates(
          failedGates
        ),
      aliasMutation: null,
      evidence:
        championEvaluation
    };
  }

  const improvement =
    round12(
      challenger.evaluation!.accuracy -
      championEvaluation.accuracy
    );

  /*
   * Challenger must meet minimum improvement.
   *
   * There is no failure code specified for insufficient
   * improvement, so this is a retain decision without
   * adding a gate failure.
   */

  if (
    improvement <
    policy.minImprovement
  ) {
    return {
      action: "retain",
      championVersion,
      selectedVersion:
        champion.version,
      eligibleVersions,
      failedGates:
        sortFailedGates(
          failedGates
        ),
      aliasMutation: null,
      evidence:
        championEvaluation
    };
  }

  /*
   * Promote.
   */

  return {
    action: "promote",
    championVersion,
    selectedVersion:
      challenger.version,
    eligibleVersions,
    failedGates:
      sortFailedGates(
        failedGates
      ),
    aliasMutation: {
      alias: "champion",
      version:
        challenger.version
    },
    evidence:
      challenger.evaluation!
  };
}

/* ============================================================
   FAILED GATES SORT
   ============================================================ */

function sortFailedGates(
  input: FailedGates
): FailedGates {
  const output:
    FailedGates = {};

  const keys =
    Object.keys(input)
      .sort(compareUtf8);

  for (
    const key of keys
  ) {
    output[key] =
      sortCodes(input[key]);
  }

  return output;
}

/* ============================================================
   HTTP ENDPOINT
   ============================================================ */

app.post(
  "/promote",
  (
    req: Request,
    res: Response
  ) => {
    try {
      const body =
        req.body;

      /*
       * Request must be an object.
       */

      if (
        body === null ||
        typeof body !== "object" ||
        Array.isArray(body)
      ) {
        return res
          .status(400)
          .json({
            error:
              "INVALID_INPUT"
          });
      }

      const request =
        body as Record<string, unknown>;

      /*
       * Validate the specifically stated HTTP-400 cases.
       *
       * Missing policy
       * non-array versions
       * non-string championVersion
       */

      if (
        !Object.prototype.hasOwnProperty.call(
          request,
          "policy"
        ) ||
        !Array.isArray(
          request.versions
        ) ||
        typeof request.championVersion !==
          "string"
      ) {
        return res
          .status(400)
          .json({
            error:
              "INVALID_INPUT"
          });
      }

      /*
       * Fingerprint the complete selection input.
       */

      const championVersion =
        request.championVersion;

      const inputFingerprint =
        fingerprint(request);

      /*
       * Existing run.
       *
       * For this endpoint there is no explicit runId in
       * the public request. Therefore idempotency is based
       * on the resulting champion alias state rather than
       * a user-supplied run ID.
       *
       * We still keep the latest response keyed by its
       * fingerprint so exact replays can return unchanged.
       */

      const stored =
        runs.get(
          inputFingerprint
        );

      if (stored) {
        return res
          .status(200)
          .json(
            stored.response
          );
      }

      /*
       * If an alias was previously promoted, and this exact
       * request still identifies the old champion, the
       * original promotion response remains the frozen
       * result for that request.
       */

      const response =
        processPromotion(
          request
        );

      /*
       * Store complete response.
       */

      runs.set(
        inputFingerprint,
        {
          fingerprint:
            inputFingerprint,
          response
        }
      );

      /*
       * Apply alias mutation only after response is
       * successfully computed.
       */

      if (
        response.action ===
          "promote" &&
        response.aliasMutation
      ) {
        championAlias =
          response.aliasMutation.version;
      }

      /*
       * Prevent unused-variable TypeScript warning
       * in environments with noUnusedLocals enabled.
       */

      void championAlias;
      void championVersion;

      return res
        .status(200)
        .json(response);

    } catch (error) {
      console.error(error);

      return res
        .status(500)
        .json({
          error:
            "INTERNAL_ERROR"
        });
    }
  }
);

/* ============================================================
   SERVER
   ============================================================ */

const PORT =
  Number(process.env.PORT) || 3000;

app.listen(
  PORT,
  () => {
    console.log(
      `Model registry gate running on port ${PORT}`
    );
  }
);
