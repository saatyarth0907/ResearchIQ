-- Fresh database setup; IF NOT EXISTS does not migrate existing tables.

CREATE TABLE IF NOT EXISTS countries (
    country_code VARCHAR(3) PRIMARY KEY,
    country_name VARCHAR(100) NOT NULL
);

CREATE TABLE IF NOT EXISTS inflation_data (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    country_code VARCHAR(3) NOT NULL,

    year INTEGER NOT NULL,

    inflation DOUBLE PRECISION NOT NULL,

    CONSTRAINT finite_inflation CHECK (
        inflation > '-Infinity'::float8 AND inflation < 'Infinity'::float8
    ),

    CONSTRAINT fk_country
        FOREIGN KEY (country_code)
        REFERENCES countries(country_code),

    CONSTRAINT valid_year
        CHECK (year BETWEEN 1900 AND 2100),

    CONSTRAINT unique_country_year
        UNIQUE (country_code, year)
);
