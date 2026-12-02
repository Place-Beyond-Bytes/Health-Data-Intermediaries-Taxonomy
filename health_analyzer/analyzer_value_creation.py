"""Value Creation analyzer: classifies health data intermediaries on the Value Creation taxonomy dimensions.

This is the only analyzer that also produces the "Health Data Intermediary" and "Data Intermediary" columns.
"""

from .taxonomy_base import (
    FieldSpec,
    TaxonomyAnalyzer,
    run_analysis_pipeline,
    run_standalone,
    taxonomy_dimension,
)

HEALTH_DATA_INTERMEDIARY_FIELD = FieldSpec(
    key="health_data_intermediary",
    header="Health Data Intermediary",
    instruction=(
        'Classify whether the organisation acts as a health data intermediary, defined as an organisational actor '
        'whose core role is to connect distinct providers and users of health-related data by enabling or '
        'coordinating their sharing, access, or joint use, including the arrangements needed to make those data '
        'usable and govern their access, protection, and permitted uses. This role can be performed through '
        'technical infrastructure (e.g., data platforms, catalogues, Trusted Research Environments, secure '
        'processing environments, federated networks), organisational arrangements (e.g., consortia, data '
        'cooperatives, biobank or registry networks) or governance services (e.g., consent management, data '
        'access procedures, de-identification). The organisation does not need a particular legal status (e.g., '
        'registration under the Data Governance Act or designation under the European Health Data Space '
        'Regulation), and it does not need to operate exclusively digitally. Providers and users can be '
        'organisations or individuals (e.g., patients who share their own data). Health-related data include '
        'clinical, genomic, registry, biobank, administrative, public health and wellness or lifestyle data. '
        'Mark "Yes" if the scraped text shows that connecting separate providers and users of health-related data '
        'is a core role of the organisation. Mark "No" if the organisation only handles data on behalf of a single '
        "customer, under that customer's instructions, for that customer's own use (data processor, e.g., a "
        'hosting or EHR vendor); if it only manages data within its own organisation (e.g., an internal data lake, '
        'or a hospital giving its own researchers access to its own data); if sharing data with others is only '
        'incidental to a different core business; or if the data are not health-related. Mark "Unclear" if the '
        'scraped text describes health-related data activities but does not make clear whether connecting '
        'separate providers and users is a core role of the organisation.\n'
        'Output: exactly one of "Yes", "No" or "Unclear".'
    ),
    allowed=("Yes", "No", "Unclear"),
    single=True,
    fallback="Unclear",
)

DATA_INTERMEDIARY_FIELD = FieldSpec(
    key="data_intermediary",
    header="Data Intermediary",
    instruction=(
        'Classify whether the company acts as a data intermediary, meaning it operates a digital platform that '
        'enables, facilitates, or brokers the sharing or exchange of data between distinct organisations, '
        'including data exchanges, secure data platforms, and Trusted Research Environments (TREs) where multiple '
        'organisations can upload, access, or work with datasets, the defining feature being that the platform\'s '
        'role is to connect separate parties around data sharing rather than to serve a single customer\'s own '
        'purposes; mark "No" if the company only handles data on behalf of a single customer, under that '
        'customer\'s instructions, for that customer\'s own use (data processor), or if it only manages data '
        'within its own organisation (e.g., an internal data lake) with no sharing between distinct external '
        'parties; mark "Unclear" if the scraped text describes data activity but does not make clear whether the '
        'platform connects separate parties or only serves one; and output ONLY one of: Yes, No, or Unclear.'
    ),
    allowed=("Yes", "No", "Unclear"),
    single=True,
    fallback="Unclear",
)

VALUE_CREATION_DIMENSIONS = [
    taxonomy_dimension(
        key="value_creation_logic",
        header="Value Creation Logic",
        name="Value creation logic",
        focus="the core mechanism through which the intermediary creates value for data holders and data users",
        characteristics=[
            ("Matchmaking", "Creates value by bringing data providers and data users together so that an exchange can occur; and leaves the actual transaction largely to the parties. (e.g., matchmaking and community building)."),
            ("Brokered intermediation", "The data pass through the intermediary, which monitors the exchange and compliance with usage and access policies during it, without taking control of the data as its own product to resell."),
            ("Analytics-enabled enrichment", "Creates value by processing data, i.e., analysing, visualising, aggregating and reporting them (e.g., automatic analysis with results presented in dashboards)."),
            ("Research infrastructure provision", "Provides infrastructure, tools or cohorts that make health data usable for research."),
            ("Compliance / trust intermediation", "Creates value by taking on legal and governance compliance on behalf of participants, so that users do not have to address legal questions themselves (e.g., assigning and enforcing decision rights and accountabilities over data)."),
            ("Access enablement", "Creates value by providing access to health data or the organisations that hold that access that would otherwise be siloed, restricted or unavailable to users."),
        ],
    ),
    taxonomy_dimension(
        key="key_activity",
        header="Key Activity",
        name="Key activity",
        focus="the intermediary's primary operational function(s) in enabling the sharing, access or reuse of health data",
        characteristics=[
            ("Data integration & harmonisation", "Makes data from different sources interoperable, in particular semantically, so that clinical data can be reused together."),
            ("Matching / discovery", "Helps participants find what exists: matchmaking between providers and users (including parties previously unknown to one another) and data or service catalogues."),
            ("Data curation & quality work", "Prepares data on behalf of participants so that unknown future users can use them beyond their original context, either by performing quality checks (e.g., completeness and plausibility) or by disclosing provenance so that users can judge quality themselves."),
            ("Analytics-as-a-service", "Performs analysis, visualisation, aggregation or reporting on behalf of users as a service, rather than merely enabling users to analyse data themselves."),
            ("Ecosystem orchestration", "Coordinates the collaboration and builds and sustains the participant base, e.g., community building, supporting ecosystem formation, connecting stakeholders who share thematic concerns, and mediating between compliance requirements and participants' innovation aims; separate from handling individual transactions."),
            ("Secure infrastructure-as-a-service", "Operates secure storage or computing environments (e.g., TREs, secure processing environments, data clean rooms) that are offered to others as a service, but not as a SAAS."),
        ],
    ),
    taxonomy_dimension(
        key="data_work_intensity",
        header="Data Work Intensity",
        name="Data work intensity",
        focus="the extent to which the intermediary transforms, structures, harmonises or generates health data before they are exchanged or used",
        characteristics=[
            ("Raw pass-through", "The intermediary does not intervene in the data that pass through it; it explicitly offers no data quality, verification or transformation services."),
            ("Light structuring (metadata only)", "The intermediary works with rich, machine-actionable metadata to make data findable and reusable, without changing the data themselves (e.g., providers supply metadata sets rather than datasets)."),
            ("Heavy harmonisation (FHIR / OMOP mapping)", "Source data are mapped to a standard or common data model (e.g., FHIR, OMOP) as a precondition before they can be used or analysed."),
            ("Synthetic / derived data generation", "Synthetic data are generated so that data can be used, models trained and results shared without exposing personal details."),
        ],
    ),
    taxonomy_dimension(
        key="governance_model",
        header="Governance Model",
        name="Governance model",
        focus="how control over data and intermediary operations is organised, including where data reside and how governance responsibilities are distributed",
        characteristics=[
            ("Centralised", "A single controlling actor holds and mediates the data: data are stored on the intermediary's own infrastructure (e.g., end-to-end encrypted cloud storage) or processed within environments it controls."),
            ("Federated (data stays at source)", "Data remain with the provider and are made available for processing without being released; exchange proceeds through agreed rules and connectors rather than central pooling (e.g., data space architectures)."),
            ("Decentralised (data-sovereign)", "Control sits with the individual rather than an institutional holder: individuals keep their own data on their own devices or in personal vaults and retain control over them (e.g., data cooperatives)."),
            ("Contractual / agreement-based governance", "Governance relies mainly on contracts and agreements, e.g., data use or data access agreements, consortium agreements or data access committees. May be combined with the characteristics above."),
        ],
    ),
    taxonomy_dimension(
        key="network_effect_type",
        header="Network Effect Type",
        name="Network effect type",
        focus="how the value of the intermediary's service increases as participation, data availability or use grows",
        characteristics=[
            ("Same-side", "Participation by one group raises the value for others in the same group."),
            ("Cross-side (matching-driven)", "Participation on one side raises the value of the intermediary for the other side (e.g., more data providers attract more data users and vice versa)."),
            ("Data-driven", "The service improves as data accumulate, and user value rises accordingly (distinct from algorithms improving through use)."),
        ],
    ),
    taxonomy_dimension(
        key="unique_selling_proposition",
        header="Unique Selling Proposition (USP)",
        name="Unique Selling Proposition (USP)",
        focus="the primary source(s) of differentiation that the intermediary emphasises compared with alternatives",
        characteristics=[
            ("Aggregation novelty", "Differentiates through new transaction content, i.e., what is brought together and offered (e.g., merging data from different sources, biobanks pooling volunteers' samples and data, a registry centre combining several registries)."),
            ("Access novelty", "Differentiates through new transaction structures that make exchanges possible which were not possible before (e.g., data that existed but could not be reached, such as rare disease data, become available to users)."),
            ("Analytical novelty", "Differentiates through new capabilities brought to the data (e.g., automatic analysis of data linked with visualisation and dashboards)."),
            ("Regulatory / trust novelty", "Differentiates by creating confidence among participants, i.e., by being demonstrably safe to transact with (e.g., certification as a trustworthy intermediary, compliance services)."),
        ],
    ),
    taxonomy_dimension(
        key="interoperability_standards",
        header="Interoperability Standards",
        name="Interoperability standards",
        focus="the interoperability standards the intermediary commits to and how it enables interoperability across health data sources",
        characteristics=[
            ("Proprietary / non-standardised", "Data are not, or only partially, conformant with recognised interoperability standards such as FHIR."),
            ("Single-standard conformant (FHIR, OMOP)", "Data conform to an established interoperability standard (e.g., FHIR) or are mapped into a common data model (e.g., OMOP) on which the intermediary operates."),
            ("Standard-agnostic with mapping services", "The intermediary commits to no single standard and instead offers translation between formats (e.g., a connector that converts differing data formats automatically)."),
            ("Federated semantic layer", "Semantics are reconciled across distributed nodes rather than centrally, so that data held at different sites can be explored jointly while preserving privacy."),
        ],
    ),
]


class ValueCreationAnalyzer(TaxonomyAnalyzer):
    """Extracts the intermediary classification and the Value Creation taxonomy fields."""

    analysis_name = "value creation"
    default_output_filename = "value_creation_analysis_table.csv"
    fields = [
        HEALTH_DATA_INTERMEDIARY_FIELD,
        DATA_INTERMEDIARY_FIELD,
        *VALUE_CREATION_DIMENSIONS,
    ]


def run_value_creation_analysis_pipeline(slimmed_csv_file: str, output_file: str = None) -> str:
    """Run the Value Creation analysis pipeline. Returns the path of the output CSV."""
    return run_analysis_pipeline(ValueCreationAnalyzer, slimmed_csv_file, output_file)


if __name__ == "__main__":
    run_standalone(ValueCreationAnalyzer, "Health Data Intermediaries - Value Creation Analyzer")
