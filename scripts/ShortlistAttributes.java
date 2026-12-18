import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.File;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import vn.softdreams.materialmatchingservice.query.AttributeExtractor;
import vn.softdreams.materialmatchingservice.query.QueryFeatures;
import vn.softdreams.materialmatchingservice.query.QueryNormalizer;
import vn.softdreams.materialmatchingservice.ranking.AttributeValidationResult;
import vn.softdreams.materialmatchingservice.ranking.MaterialAttributeValidator;
import vn.softdreams.materialmatchingservice.retrieval.es.MaterialSearchDocument;
import vn.softdreams.materialmatchingservice.retrieval.es.MaterialSearchProperties;
import vn.softdreams.materialmatchingservice.retrieval.es.MaterialSearchUnit;

/** Exports real Engine validator results; no ES/DB/application is started. */
public class ShortlistAttributes {
    public static void main(String[] args) throws Exception {
        ObjectMapper mapper = new ObjectMapper();
        AttributeExtractor extractor = new AttributeExtractor();
        QueryNormalizer normalizer = new QueryNormalizer();
        MaterialSearchProperties properties = new MaterialSearchProperties();
        MaterialAttributeValidator validator = new MaterialAttributeValidator(extractor, properties);
        Map<String, Object> output = new LinkedHashMap<>();
        for (JsonNode row : mapper.readTree(new File(args[0]))) {
            String name = row.path("query").path("name").asText();
            QueryFeatures features = new QueryFeatures(name, name, normalizer.toLexicalKey(name),
                name, Collections.emptyList(), extractor.extract(name));
            List<Map<String, Object>> values = new ArrayList<>();
            for (JsonNode candidate : row.path("candidates")) {
                MaterialSearchDocument document = new MaterialSearchDocument();
                document.setMaterialGoodsName(candidate.path("name").asText());
                if (!candidate.path("unit").isNull()) {
                    MaterialSearchUnit unit = new MaterialSearchUnit();
                    unit.setUnitName(candidate.path("unit").asText());
                    document.setUnits(Collections.singletonList(unit));
                }
                AttributeValidationResult validation = validator.validate(features, document);
                boolean exact = normalizer.toLexicalKey(name).equals(
                    normalizer.toLexicalKey(document.getMaterialGoodsName()));
                double penalty = exact ? 0d : validation.getPenalty()
                    + (validation.isHardRejected() ? properties.getAttributes().getHardPenalty() : 0d);
                if (properties.getAttributes().getHardPenalty() < 0d) {
                    throw new IllegalArgumentException("This exporter requires penalty mode");
                }
                Map<String, Object> value = new LinkedHashMap<>();
                value.put("exact", exact);
                value.put("penalty", penalty);
                value.put("hard_conflicts", validation.getHardConflicts());
                value.put("soft_conflicts", validation.getSoftConflicts());
                values.add(value);
            }
            output.put(row.path("query_id").asText(), values);
        }
        mapper.writerWithDefaultPrettyPrinter().writeValue(new File(args[1]), output);
    }
}
