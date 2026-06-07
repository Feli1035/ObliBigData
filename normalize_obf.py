from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, explode, split, trim,
    monotonically_increasing_id, regexp_replace, initcap
)
import os

INPUT_FILE = "en.openbeautyfacts.org.products.csv"
OUTPUT_DIR = "output"

spark = SparkSession.builder \
    .appName("OBF Normalization") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

print("Leyendo CSV...")
df = spark.read.csv(
    INPUT_FILE,
    header=True,
    inferSchema=False,
    sep="\t",
    quote='"',
    escape='"',
    multiLine=True,
    encoding="UTF-8"
)
print(f"Filas totales: {df.count()}")

# ── products ──────────────────────────────────────────────────────────────────
print("Extrayendo tabla: products")
products = df.select(
    col("code").alias("product_id"),
    col("product_name"),
    col("abbreviated_product_name"),
    col("generic_name"),
    col("quantity"),
    col("url"),
    col("creator"),
    col("created_datetime"),
    col("last_modified_datetime"),
    col("image_url"),
    col("completeness"),
    when(col("ingredients_analysis_tags").contains("en:vegan"), True)
        .otherwise(False).alias("is_vegan"),
    when(col("ingredients_analysis_tags").contains("en:palm-oil-free"), True)
        .otherwise(False).alias("is_palm_oil_free"),
).filter(col("product_id").isNotNull() & (col("product_id") != ""))

# ── funcion generica para entidades multi-valor ───────────────────────────────
def normalize_entity(df, tag_col, entity_name):
    exploded = (
        df.select(col("code").alias("product_id"), col(tag_col))
          .filter(col(tag_col).isNotNull() & (col(tag_col) != ""))
          .select(
              col("product_id"),
              explode(split(col(tag_col), ",")).alias(f"{entity_name}_tag")
          )
    )
    exploded = exploded.withColumn(
        f"{entity_name}_tag", trim(col(f"{entity_name}_tag"))
    ).filter(col(f"{entity_name}_tag") != "")

    dim = exploded.select(f"{entity_name}_tag").distinct()
    dim = dim.withColumn(f"{entity_name}_id", monotonically_increasing_id())
    dim = dim.withColumn(
        f"{entity_name}_name",
        initcap(
            regexp_replace(
                regexp_replace(col(f"{entity_name}_tag"), r"^[a-z]{2}:", ""),
                "-", " "
            )
        )
    )

    junction = (
        exploded.join(dim, f"{entity_name}_tag")
                .select("product_id", f"{entity_name}_id")
    )

    return dim, junction

# ── entidades a normalizar ─────────────────────────────────────────────────────
ENTITIES = {
    "brands":      "brands_tags",
    "categories":  "categories_tags",
    "countries":   "countries_tags",
    "packaging":   "packaging_tags",
    "ingredients": "ingredients_tags",
    "labels":      "labels_tags",
    "additives":   "additives_tags",
    "allergens":   "allergens_en",
    "traces":      "traces_tags",
    "origins":     "origins_tags",
}

tables = {"products": products}
for entity, tag_col in ENTITIES.items():
    print(f"Extrayendo tabla: {entity}")
    dim, junction = normalize_entity(df, tag_col, entity)
    tables[entity] = dim
    tables[f"product_{entity}"] = junction

# ── exportar via pandas (evita dependencia de winutils en Windows) ────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n=== Exportando tablas ===")
for name, table in tables.items():
    out_path = f"{OUTPUT_DIR}/{name}.csv"
    pdf = table.toPandas()
    pdf.to_csv(out_path, index=False, encoding="utf-8")
    print(f"  {name}: {len(pdf)} filas -> {out_path}")

# ── vista previa ──────────────────────────────────────────────────────────────
print("\n=== Vista previa: products ===")
products.show(3, truncate=50)

print("\n=== Vista previa: brands ===")
tables["brands"].show(5, truncate=50)

spark.stop()
print("\nNormalizacion completada.")
