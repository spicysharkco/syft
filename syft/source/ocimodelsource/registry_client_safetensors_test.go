package ocimodelsource

import (
	"strings"
	"testing"

	v1 "github.com/google/go-containerregistry/pkg/v1"
	"github.com/google/go-containerregistry/pkg/v1/types"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/anchore/syft/internal"
	"github.com/anchore/syft/syft/source"
)

func TestDetectModelFormat(t *testing.T) {
	tests := []struct {
		name        string
		gguf        int
		safetensors int
		expected    string
	}{
		{name: "gguf only", gguf: 2, safetensors: 0, expected: modelFormatGGUF},
		{name: "safetensors only", gguf: 0, safetensors: 3, expected: modelFormatSafeTensors},
		{name: "both prefers gguf", gguf: 1, safetensors: 1, expected: modelFormatGGUF},
		{name: "neither", gguf: 0, safetensors: 0, expected: ""},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			assert.Equal(t, test.expected, detectModelFormat(test.gguf, test.safetensors))
		})
	}
}

func TestExtractSafeTensorsLayers(t *testing.T) {
	manifest := &v1.Manifest{Layers: []v1.Descriptor{
		{MediaType: types.MediaType(safetensorsLayerMediaType), Digest: v1.Hash{Algorithm: "sha256", Hex: "a"}},
		{MediaType: types.MediaType(ggufLayerMediaType), Digest: v1.Hash{Algorithm: "sha256", Hex: "b"}},
		{MediaType: types.MediaType(safetensorsLayerMediaType), Digest: v1.Hash{Algorithm: "sha256", Hex: "c"}},
	}}
	assert.Len(t, extractSafeTensorsLayers(manifest), 2)
}

func TestModelPackSafeTensorsLayers(t *testing.T) {
	const declared = `{"config":{"format":"safetensors"}}`
	const byName = `{"config":{}}`
	raw := func(filename, title string) v1.Descriptor {
		return v1.Descriptor{
			MediaType:   internal.ModelPackRawWeightMediaType,
			Digest:      v1.Hash{Algorithm: "sha256", Hex: filename + title},
			Annotations: map[string]string{"org.cncf.model.filepath": filename, "org.opencontainers.image.title": title},
		}
	}
	named := raw("weights/a.safetensors", "ignored.onnx")
	binary := raw("weights/b.bin", "")
	companion := v1.Descriptor{MediaType: "application/vnd.cncf.model.weight.config.v1.raw"}
	archive := v1.Descriptor{MediaType: "application/vnd.cncf.model.weight.v1.tar+gzip"}
	for _, tt := range []struct {
		name   string
		config string
		layers []v1.Descriptor
		want   []v1.Descriptor
	}{
		{"config over the cataloger limit", strings.Repeat(" ", internal.MaxModelConfigBlobSize) + declared, []v1.Descriptor{named}, nil},
		{"declared shards", declared, []v1.Descriptor{named, companion, binary}, []v1.Descriptor{named, binary}},
		{"filepath before title", byName, []v1.Descriptor{named}, []v1.Descriptor{named}},
		{"title fallback", byName, []v1.Descriptor{raw("", "a.safetensors")}, []v1.Descriptor{raw("", "a.safetensors")}},
		{"declared opaque name", declared, []v1.Descriptor{raw("model.checkpoint", "")}, []v1.Descriptor{raw("model.checkpoint", "")}},
		{"ambiguous binary", byName, []v1.Descriptor{binary}, nil},
		{"duplicate weight digest", declared, []v1.Descriptor{named, named}, nil},
		{"config reused as weight", declared, []v1.Descriptor{named, {MediaType: internal.ModelPackRawWeightMediaType, Digest: v1.Hash{Algorithm: "sha256", Hex: "config"}}}, nil},
		{"malformed config", "{", []v1.Descriptor{named}, nil},
		{"format conflict", `{"config":{"format":"gguf"}}`, []v1.Descriptor{named}, nil},
		{"different raw format", declared, []v1.Descriptor{named, raw("c.gguf", "")}, nil},
		{"archived shard", declared, []v1.Descriptor{named, archive}, nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, err := modelPackSafeTensorsLayers(&v1.Manifest{Config: v1.Descriptor{Digest: v1.Hash{Algorithm: "sha256", Hex: "config"}}, Layers: tt.layers}, []byte(tt.config))
			if tt.want == nil {
				require.Error(t, err)
				assert.Empty(t, got)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tt.want, got)
		})
	}
}

func TestModelPackTrainingArgs(t *testing.T) {
	settings := v1.Descriptor{
		MediaType:   internal.ModelPackRawWeightMediaType,
		Annotations: map[string]string{"org.cncf.model.filepath": "training_args.bin"},
	}
	zip := []byte("PK\x03\x04")
	assert.True(t, isModelPackTrainingArgs(settings, zip))
	assert.False(t, isModelPackTrainingArgs(settings, []byte{64, 0, 0, 0, 0, 0, 0, 0}))
	settings.MediaType = safetensorsLayerMediaType
	assert.False(t, isModelPackTrainingArgs(settings, zip))
	settings.MediaType = internal.ModelPackRawWeightMediaType
	settings.Annotations["org.cncf.model.filepath"] = "something-else.bin"
	assert.False(t, isModelPackTrainingArgs(settings, zip))
}

func TestExtractCompanionLayers(t *testing.T) {
	manifest := &v1.Manifest{Layers: []v1.Descriptor{
		{MediaType: types.MediaType(modelFileMediaType), Digest: v1.Hash{Algorithm: "sha256", Hex: "readme"}},
		{MediaType: types.MediaType(licenseMediaType), Digest: v1.Hash{Algorithm: "sha256", Hex: "license"}},
		{MediaType: types.MediaType(safetensorsLayerMediaType), Digest: v1.Hash{Algorithm: "sha256", Hex: "weights"}},
		{MediaType: types.DockerLayer, Digest: v1.Hash{Algorithm: "sha256", Hex: "other"}},
	}}
	// only the model.file and license layers should be selected (not weights or arbitrary layers)
	assert.Len(t, extractCompanionLayers(manifest), 2)
}

func TestCalculateTotalSize(t *testing.T) {
	layers := []source.LayerMetadata{{Size: 100}, {Size: 250}, {Size: 0}}
	assert.Equal(t, int64(350), calculateTotalSize(layers))
}
