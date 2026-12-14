module;
export module vkpp.io.types;

import std;
import vulkan;
import glm;

import vkpp.texture;
import vkpp.vertex;

namespace vkpp
{

export struct png_load_runtime_args {};

export enum class ktx2_transcode_target : std::uint8_t
{
  bc7_rgba,
  etc2_rgba,
  astc_4x4_rgba,
  rgba32,
};

export [[nodiscard]]
constexpr
auto
select_ktx2_transcode_target(const vk::PhysicalDeviceFeatures& features)
  -> ktx2_transcode_target
{
  if (features.textureCompressionBC) { return ktx2_transcode_target::bc7_rgba; }
  if (features.textureCompressionETC2)
  {
    return ktx2_transcode_target::etc2_rgba;
  }
  if (features.textureCompressionASTC_LDR)
  {
    return ktx2_transcode_target::astc_4x4_rgba;
  }
  return ktx2_transcode_target::rgba32;
}

export struct ktx2_load_runtime_args
{
  std::optional<ktx2_transcode_target> transcode_target {};
};

export struct host_image
{
  std::vector<std::byte> pixels {};
  vk::Extent2D           extent {};
  vk::Format             format {vk::Format::eR8G8B8A8Srgb};
  std::uint32_t          mip_levels_present {1U};
  texture_mip_policy     suggested_mip_policy {
    texture_mip_policy::generate_gpu_blit
  };
};

export struct host_image_mip_chain
{
  std::vector<std::byte>      texels {};
  std::vector<vk::DeviceSize> level_offsets {};
  vk::Extent2D                base_extent {};
  vk::Format                  format {};
  std::uint32_t               mip_levels_present {1U};
  texture_mip_policy          suggested_mip_policy {
    texture_mip_policy::upload_precomputed_chain
  };
};

template<std::size_t Components>
using attribute_mdspan = std::mdspan<
  const float,
  std::extents<std::size_t, std::dynamic_extent, Components>
>;

export struct mesh_streams_cpu
{
  std::vector<float>           positions {};
  std::vector<float>           colors {};
  std::vector<float>           texcoords {};
  std::vector<float>           normals {};
  std::vector<std::byte>       indices {};
  std::optional<std::uint32_t> material_index {};
  vk::IndexType                index_type {vk::IndexType::eUint16};
  std::uint32_t                vertex_count {0U};
  std::uint32_t                index_count {0U};

  [[nodiscard]]
  auto
  positions_view() const -> attribute_mdspan<3>
  { return attribute_mdspan<3> {positions.data(), vertex_count}; }

  [[nodiscard]]
  auto
  colors_view() const -> attribute_mdspan<3>
  { return attribute_mdspan<3> {colors.data(), vertex_count}; }

  [[nodiscard]]
  auto
  texcoords_view() const -> attribute_mdspan<2>
  { return attribute_mdspan<2> {texcoords.data(), vertex_count}; }

  [[nodiscard]]
  auto
  normals_view() const -> attribute_mdspan<3>
  { return attribute_mdspan<3> {normals.data(), vertex_count}; }
};

export struct mesh_cpu
{
  std::vector<mesh_streams_cpu> primitives {};
};

export struct mesh_interleaved_cpu
{
  std::vector<std::byte> vertices {};
  std::vector<std::byte> indices {};
  vk::IndexType          index_type {vk::IndexType::eUint16};
  std::uint32_t          vertex_count {0U};
  std::uint32_t          index_count {0U};
};

export [[nodiscard]]
auto
pack_interleaved_vertices(const mesh_streams_cpu& streams)
  -> mesh_interleaved_cpu
{
  mesh_interleaved_cpu packed {
    .indices      = streams.indices,
    .index_type   = streams.index_type,
    .vertex_count = streams.vertex_count,
    .index_count  = streams.index_count,
  };
  packed.vertices.resize(streams.vertex_count * sizeof(vertex));
  auto* out = std::start_lifetime_as_array<vertex>(
    packed.vertices.data(), streams.vertex_count);

  const attribute_mdspan<3> positions = streams.positions_view();
  const attribute_mdspan<3> colors    = streams.colors_view();
  const attribute_mdspan<2> texcoords = streams.texcoords_view();

  for (auto index : std::views::indices(streams.vertex_count))
  {
    const auto xyz = std::submdspan(positions, index, std::full_extent);
    const auto rgb = std::submdspan(colors, index, std::full_extent);
    const auto uv  = std::submdspan(texcoords, index, std::full_extent);
    glm::vec3  n_xyz {0.0F, 1.0F, 0.0F};
    if (streams.normals.size() >= (index + 1UZ) * 3UZ)
    {
      const auto normals =
        std::submdspan(streams.normals_view(), index, std::full_extent);
      n_xyz = {normals[ 0 ], normals[ 1 ], normals[ 2 ]};
    }

    out[ index ] = vertex {
      .position            = {xyz[ 0 ], xyz[ 1 ], xyz[ 2 ]},
      .normal              = n_xyz,
      .color               = {rgb[ 0 ], rgb[ 1 ], rgb[ 2 ]},
      .texture_coordinates = {uv[ 0 ], uv[ 1 ]},
    };
  }

  return packed;
}

export enum class image_color_space : std::uint8_t
{
  srgb,
  linear,
};

export [[nodiscard]]
constexpr
auto
to_linear_format(vk::Format format) -> vk::Format
{
  switch (format)
  {
  case vk::Format::eR8G8B8A8Srgb : return vk::Format::eR8G8B8A8Unorm;
  case vk::Format::eBc7SrgbBlock : return vk::Format::eBc7UnormBlock;
  case vk::Format::eEtc2R8G8B8A8SrgbBlock :
    return vk::Format::eEtc2R8G8B8A8UnormBlock;
  case vk::Format::eAstc4x4SrgbBlock : return vk::Format::eAstc4x4UnormBlock;
  default                            : return format;
  }
}

export namespace gltf
{

enum class content_policy : std::uint8_t
{
  geometry_only,
  geometry_and_materials,
  geometry_and_host_images,
};

struct load_runtime_args
{
  content_policy         content {content_policy::geometry_only};
  bool                   load_external_buffers {true};
  bool                   load_external_images {true};
  bool                   enable_texture_basisu {true};
  bool                   prefer_basisu_image {true};
  ktx2_load_runtime_args ktx2 {};
};

struct texture_ref_cpu
{
  std::optional<std::uint32_t> image_index {};
  std::optional<std::uint32_t> basisu_image_index {};
  std::optional<std::uint32_t> sampler_index {};
};

enum class alpha_mode : std::uint8_t
{
  opaque,
  mask,
  blend,
};

struct texture_use_cpu
{
  std::uint32_t     texture_index {};
  std::uint32_t     texcoord_index {};
  image_color_space color_space {image_color_space::srgb};
};

// PBR structs from https://www.khronos.org/gltf/pbr/
struct transmission_t
{
  float                          factor {0.0F};
  std::optional<texture_use_cpu> texture {};
};

struct clearcoat_t
{
  float                          factor {0.0F};
  float                          roughness_factor {0.0F};
  float                          normal_scale {1.0F};
  std::optional<texture_use_cpu> texture {};
  std::optional<texture_use_cpu> roughness_texture {};
  std::optional<texture_use_cpu> normal_texture {};
};

struct volume_t {};
struct ior_t {};
struct specular_t {};
struct sheen_t {};
struct iridescence_t {};
struct anisotropy_t {};
struct dispersion_t {};
struct emissive_strenght_t {};
struct unlit_t {};

struct material_cpu
{
  std::array<float, 4> base_color_factor {
    1.0F,
    1.0F,
    1.0F,
    1.0F,
  };
  float                          metallic_factor {1.0F};
  float                          roughness_factor {1.0F};
  transmission_t                 transmission {};
  clearcoat_t                    clearcoat {};
  volume_t                       volume {};
  ior_t                          ior {};
  specular_t                     specular {};
  sheen_t                        sheen {};
  iridescence_t                  iridescence {};
  anisotropy_t                   anisotropy {};
  dispersion_t                   dispersion {};
  emissive_strenght_t            emissive_strenght {};
  unlit_t                        unlit {};
  std::optional<texture_use_cpu> base_color_texture {};
  std::optional<texture_use_cpu> metallic_roughness_texture {};
  std::optional<texture_use_cpu> normal_texture {};
  float                          normal_scale {1.0F};
  std::optional<texture_use_cpu> occlusion_texture {};
  float                          occlusion_strength {1.0F};
  std::optional<texture_use_cpu> emissive_texture {};
  std::array<float, 3>           emissive_factor {
    0.0F,
    0.0F,
    0.0F,
  };
  vkpp::gltf::alpha_mode alpha_mode {vkpp::gltf::alpha_mode::opaque};
  float                  alpha_cutoff {0.5F};
  bool                   double_sided {false};
};

struct sampler_cpu
{
  vk::Filter             mag_filter {vk::Filter::eLinear};
  vk::Filter             min_filter {vk::Filter::eLinear};
  vk::SamplerMipmapMode  mipmap_mode {vk::SamplerMipmapMode::eLinear};
  vk::SamplerAddressMode address_u {vk::SamplerAddressMode::eRepeat};
  vk::SamplerAddressMode address_v {vk::SamplerAddressMode::eRepeat};
  float                  max_lod {vk::LodClampNone};
};

struct draw_item_cpu
{
  std::uint32_t         primitive_index {0U};
  std::array<float, 16> world_transform {};
};

enum class image_kind : std::uint8_t
{
  encoded_png,
  encoded_jpeg,
  encoded_ktx2,
  encoded_other,
};

struct image_source_cpu
{
  image_kind             kind {};
  std::vector<std::byte> encoded_bytes {};
  std::filesystem::path  debug_uri {};
};

struct host_image_cpu
{
  std::optional<host_image>           decoded {};
  std::optional<host_image_mip_chain> mip_chain {};
};

struct realized_host_image_cpu
{
  std::uint32_t     source_index {};
  image_color_space color_space {image_color_space::srgb};
  host_image_cpu    image {};
};

struct asset_cpu
{
  mesh_cpu                             meshes {};
  std::vector<material_cpu>            materials {};
  std::vector<texture_ref_cpu>         textures {};
  std::vector<image_source_cpu>        image_sources {};
  std::vector<realized_host_image_cpu> host_images {};
  std::vector<sampler_cpu>             samplers {};
  std::vector<draw_item_cpu>           draw_list {};
};

struct host_image_realization_key
{
  std::uint32_t     source_index {};
  image_color_space color_space {image_color_space::srgb};

  [[nodiscard]]
  friend
  auto
  operator ==(
    const host_image_realization_key&, const host_image_realization_key&)
    -> bool = default;
};

struct texture_role_slots
{
  std::optional<std::uint32_t> srgb {};
  std::optional<std::uint32_t> linear {};
};

} // namespace gltf
} // namespace vkpp
