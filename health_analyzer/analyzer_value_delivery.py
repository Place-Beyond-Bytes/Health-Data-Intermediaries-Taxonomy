"""Value Delivery analyzer: classifies health data intermediaries on the Value Delivery taxonomy dimensions."""

from .taxonomy_base import (
    TaxonomyAnalyzer,
    run_analysis_pipeline,
    run_standalone,
    taxonomy_dimension,
)

VALUE_DELIVERY_DIMENSIONS = [
    taxonomy_dimension(
        key="data_category",
        header="Data Category (EHDS Art. 51-aligned)",
        name="Data category (EHDS Art. 51-aligned)",
        focus="the type(s) of health data made available through the intermediary",
        characteristics=[
            ("EHR / clinical", "Electronic health records and other records collected in the course of care."),
            ("Genomic & omics", "Genomic and other omics data, which are handled separately from clinical records because of their sensitivity and structure."),
            ("Registries", "Data from registries (e.g., a cancer registry centre aggregating data from several registries)."),
            ("Wellness / lifestyle", "Data from wellness applications, wearables and the Internet of Medical Things (IoMT)."),
            ("Administrative / claims", "Claims and reimbursement data."),
            ("Biobank-linked", "Data from biobanks, i.e., data linked to samples collected from volunteers and made available to researchers."),
            ("Public health surveillance", "Public health and population data, often needed at speed (e.g., during a pandemic)."),
            ("Aggregated / statistical", "Derived statistical output exchanged as an object in its own right, separate from the record-level data it is computed from."),
        ],
    ),
    taxonomy_dimension(
        key="data_primacy",
        header="Data Primacy",
        name="Data primacy",
        focus="whether the exchanged data were originally collected for their primary purpose or are being reused for secondary purposes",
        characteristics=[
            ("Primary (purpose-collected)", "Data are used for the purpose for which they were collected."),
            ("Secondary (repurposed)", "Data are used for purposes other than those for which they were collected (e.g., purposes other than care delivery)."),
        ],
    ),
    taxonomy_dimension(
        key="data_structure",
        header="Data Structure",
        name="Data structure",
        focus="the structural format(s) of the health data made available through the intermediary",
        characteristics=[
            ("Structured", "Structured records, e.g., data mapped into a common structured data model."),
            ("Semi-structured", "Partly structured data such as JSON/XML documents or FHIR resources."),
            ("Unstructured", "Narrative and note-based records."),
            ("Multi-modal (incl. imaging / signal)", "Data spanning several modalities that cannot be reduced to a single tabular form (e.g., clinical and genomic data together, imaging such as radiology data)."),
            ("Encrypted", "Data are exchanged or processed in encrypted form that recipients cannot read directly (e.g., homomorphic encryption, secure multi-party computation)."),
        ],
    ),
    taxonomy_dimension(
        key="data_lifecycle_position",
        header="Data Lifecycle Position",
        name="Data lifecycle position",
        focus="the stage(s) of the health data lifecycle at which the intermediary primarily operates",
        extra='If the intermediary covers all stages from collection to reuse, return "Full-stack" alone.',
        characteristics=[
            ("Collection point", "The intermediary generates or collects the data it provides itself, rather than sourcing them from others."),
            ("Harmonisation / curation layer", "The intermediary prepares data rather than using them, i.e., makes data collected elsewhere ready for reuse by future users."),
            ("Access / discovery layer", "The intermediary's contribution is making data findable and reachable (e.g., data and service catalogues, access provision), rather than preparing or analysing them."),
            ("Analytics / reuse layer", "The intermediary exploits or offers processing of data that are already accessible."),
            ("Full-stack", "A single actor is involved throughout the lifecycle, offering a wide range of services from data provision to governance and data services."),
        ],
    ),
    taxonomy_dimension(
        key="identifiability_state_at_exchange",
        header="Identifiability State at Exchange",
        name="Identifiability state at exchange",
        focus="the level(s) of identifiability of the health data when they are made available to data users",
        extra='"Customer dependent" or "Customer type dependent" may be combined with the identifiability levels that the text explicitly names.',
        characteristics=[
            ("Identifiable", "Data permit identification of individuals; provided only in defined circumstances, typically on the basis of consent (for defined or undefined periods or per individual access)."),
            ("Pseudonymised", "Data are pseudonymised, a form permitted where the purpose cannot be achieved with anonymised data (e.g., pseudonymisation offered as a service, as in data trusts)."),
            ("Anonymised", "Data are altered so that the individual can no longer be identified, reducing re-identification risk at the cost of analytic utility."),
            ("Synthetic", "Synthetic data are exchanged instead of original records, so that sensitive data can be used without exposing personal details."),
            ("Aggregated", "Only aggregated results or statistics are made available, not individual-level data."),
            ("Customer dependent", "The identifiability level is set individually for each customer or project (e.g., per contract or data permit)."),
            ("Customer type dependent", "The identifiability level differs systematically by type of customer (e.g., academic vs. commercial, public vs. private)."),
        ],
    ),
    taxonomy_dimension(
        key="access_modality_receiver",
        header="Access Modality (Receiver)",
        name="Access modality",
        focus="how data users access or receive health data through the intermediary",
        characteristics=[
            ("Download / export", "The data are transferred to and received by the data user (e.g., downloads, possibly limited by usage policies on the number of downloads or users)."),
            ("Secure processing environment (data-stays-put)", "Data users submit analyses into a controlled environment, under permit, and never hold the data themselves."),
            ("Federated query", "Analyses are brought to the data at distributed sites, and the querying party receives results computed across the sites rather than records."),
        ],
    ),
    taxonomy_dimension(
        key="demand_side_participants",
        header="Demand-Side Participants (Customers)",
        name="Demand-side participants (customers)",
        focus="the types of organisations or actors that use health data obtained through the intermediary",
        characteristics=[
            ("Pharma / biotech", "Commercial users pursuing development and innovation related to medicinal products."),
            ("Academic research", "Researchers using data for research purposes (e.g., using pooled biobank or registry data, often reporting results back)."),
            ("Hospitals / HCPs", "Care providers such as clinicians and nursing staff (who may appear on the supply side as well)."),
            ("MedTech / digital health startups", "Companies that build their own applications on the data and need access and tooling rather than delivered datasets (e.g., software developers building new health applications)."),
            ("Insurers / payers", "Health insurers and other payers."),
            ("Public sector / regulators", "Regulators and policymakers whose use of data follows a statutory rather than commercial logic."),
        ],
    ),
    taxonomy_dimension(
        key="supply_side_participants",
        header="Supply-Side Participants (Data Providers)",
        name="Supply-side participants (data providers)",
        focus="the types of organisations or actors that provide health data through the intermediary",
        characteristics=[
            ("Hospitals / clinical networks", "Healthcare providers holding clinical data, including multi-site clinical data holdings."),
            ("Registries", "Registries supplying data (some of which themselves aggregate data from several registries)."),
            ("Biobanks", "Biobanks that collect samples and data from volunteers and make them available."),
            ("Patients / citizens (direct)", "Individuals who decide themselves who may access their data and which data to pass on."),
            ("Wearable / app vendors", "Providers of wellness applications, wearables or IoMT devices supplying the data these generate."),
            ("Insurers", "Health insurers and other payers supplying their data."),
            ("Multi-source aggregators", "Actors that assemble data from multiple holders and supply them onward, including intermediaries supplying other intermediaries."),
        ],
    ),
    taxonomy_dimension(
        key="marketplace_participant_configuration",
        header="Marketplace Participant Configuration",
        name="Marketplace participant configuration",
        focus="the configuration of participants involved in the data sharing facilitated by the intermediary",
        characteristics=[
            ("B2B", "Organisations exchange with organisations (business-to-business)."),
            ("C2B (patient-mediated)", "Individuals form one side: supply originates with individuals, who decide who may access their data and consent to each act of sharing, and flows to institutional users (e.g., organisations)."),
            ("B2C", "Organisations make data or data-based services available to individuals (e.g., patients)."),
            ("B2G", "Services are provided to government or public authorities."),
        ],
    ),
    taxonomy_dimension(
        key="geographic_scope",
        header="Geographic Scope",
        name="Geographic scope",
        focus="the geographic reach over which the intermediary facilitates the sharing, access or reuse of health data",
        multi=False,
        extra="Select one: the widest scope explicitly supported by the text.",
        characteristics=[
            ("National", "Operates within a national boundary (e.g., access organised through bodies at Member State level)."),
            ("Regional (e.g., EEA)", "Operates under a common supranational regime across several countries (e.g., EU/EEA), distinct from both national and global reach."),
            ("Global", "Operates beyond a single jurisdiction, enabling exchange between participants across locations worldwide."),
        ],
    ),
    taxonomy_dimension(
        key="data_value_chain_delivery",
        header="Data Value Chain Delivery",
        name="Data value chain delivery",
        focus="who carries out the activities of the data value chain (e.g., collection, preparation, curation, analysis, delivery) offered by the intermediary",
        characteristics=[
            ("In-house", "The intermediary performs the activities itself with its own staff and infrastructure."),
            ("Contractor-based", "The intermediary relies on external contractors or partners (e.g., cloud, analytics or service providers) to perform key activities."),
            ("Co-produced", "The activities are performed jointly with participants such as data holders, data users or consortium members."),
        ],
    ),
]


class ValueDeliveryAnalyzer(TaxonomyAnalyzer):
    """Extracts the Value Delivery taxonomy fields."""

    analysis_name = "value delivery"
    default_output_filename = "value_delivery_analysis_table.csv"
    fields = list(VALUE_DELIVERY_DIMENSIONS)


def run_value_delivery_analysis_pipeline(slimmed_csv_file: str, output_file: str = None) -> str:
    """Run the Value Delivery analysis pipeline. Returns the path of the output CSV."""
    return run_analysis_pipeline(ValueDeliveryAnalyzer, slimmed_csv_file, output_file)


if __name__ == "__main__":
    run_standalone(ValueDeliveryAnalyzer, "Health Data Intermediaries - Value Delivery Analyzer")
