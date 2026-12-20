package internal

// ModelPack v1 media types shared by the OCI model source and AI cataloger.
// https://github.com/modelpack/model-spec/blob/main/docs/spec.md
const (
	// MaxModelConfigBlobSize is the AI cataloger's existing config limit.
	MaxModelConfigBlobSize = 1 * 1024 * 1024

	ModelPackConfigMediaType    = "application/vnd.cncf.model.config.v1+json"
	ModelPackRawWeightMediaType = "application/vnd.cncf.model.weight.v1.raw"
)

// ModelPackConfig is the subset of a v1 config used to select raw weights
// and derive their identity. Keep both readers on the same schema.
type ModelPackConfig struct {
	Config struct {
		Format string `json:"format"`
	} `json:"config"`
	Descriptor struct {
		Name     string   `json:"name"`
		Licenses []string `json:"licenses"`
	} `json:"descriptor"`
}
