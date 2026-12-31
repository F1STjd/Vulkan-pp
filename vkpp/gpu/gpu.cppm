module;
#if defined(__cpp_impl_reflection)
  #include <meta>
#endif

export module vkpp.gpu;

import std;
import vulkan;
import fiat;

import vkpp.error;
import vkpp.integer;
import vkpp.diagnostics;
import vkpp.capabilities;
import vkpp.instance;
import vkpp.device;
import vkpp.buffer;
import vkpp.buffer.upload;
import vkpp.buffer.download;
import vkpp.command;
import vkpp.command.record;
import vkpp.pipeline.compute;
import vkpp.pipeline.cache;
import vkpp.query;
export import vkpp.cstring_view;
export import :recorder;
export import :workspace;
export import :execute;
export import :zip;

namespace vkpp::gpu
{

export class context;

export template<fiat::scalar Element>
class device_array
{
public:
  [[nodiscard]]
  auto
  size() const noexcept -> std::uint32_t
  { return count_; }

  [[nodiscard]]
  auto
  size_bytes() const noexcept -> vk::DeviceSize
  { return vk::DeviceSize {count_} * sizeof(Element); }

  [[nodiscard]]
  auto
  buffer() const noexcept -> const device_address_buffer&
  { return buffer_; }

  [[nodiscard]]
  auto
  addressed_view(const device_context& device) const -> std::expected<
    buffer_view<buffer_kind::device_address, Element, addressed>,
    error_t
  >
  {
    return buffer_.template addressed_view<Element>(
      device, 0UZ, vk::DeviceSize {count_} * sizeof(Element));
  }

private:
  friend class context;

  device_array(device_address_buffer&& buffer, std::uint32_t count)
  : buffer_ {std::move(buffer)}, count_ {count}
  {}

  device_address_buffer buffer_;
  std::uint32_t         count_ {};
};

export template<fiat::soa_element Element>
class soa_array
{
public:
  [[nodiscard]]
  auto
  size() const noexcept -> std::uint32_t
  { return count_; }

  [[nodiscard]]
  auto
  buffer() const noexcept -> const device_address_buffer&
  { return buffer_; }

  [[nodiscard]]
  auto
  base_address(const device_context& device) const
    -> std::expected<std::uint64_t, error_t>
  {
    return buffer_
      .template addressed_view<std::uint32_t>(device, 0UZ, buffer_.size())
      .transform([](const auto& view) -> std::uint64_t {
        return view.device_address();
      });
  }

private:
  friend class context;

  soa_array(device_address_buffer&& buffer, std::uint32_t count)
  : buffer_ {std::move(buffer)}, count_ {count}
  {}

  device_address_buffer buffer_;
  std::uint32_t         count_ {};
};

export template<fiat::scalar Element>
class device_scalar
{
public:
  using element_type = Element;

  device_scalar(device_address_buffer&& buffer, std::uint64_t address)
  : buffer_ {std::move(buffer)}, address_ {address}
  {}

  [[nodiscard]]
  auto
  address() const noexcept -> std::uint64_t
  { return address_; }

  [[nodiscard]]
  auto
  buffer() const noexcept -> const device_address_buffer&
  { return buffer_; }

private:
  device_address_buffer buffer_;
  std::uint64_t         address_ {};
};

export struct context_create_info
{
  cstring_view                      name {"vkpp-gpu"};
  bool                              enable_validation {false};
  std::optional<diagnostic_buffer&> diagnostics {};
  std::uint32_t                     group_size {256U};
  std::filesystem::path             pipeline_cache_path {};
};

template<class Element, class Stage>
struct kernel_traits;

template<fiat::scalar Element, class Stage>
  requires fiat::archetype_stage<Stage, Element>
struct kernel_traits<Element, Stage>
{
  static constexpr auto words = fiat::compile<
    Element,
    Stage,
    fiat::collective_method::workgroup,
    Stage::schedule.scan.value_or(fiat::scan_method::reduce_then_scan)
  >(Stage {});
  static constexpr auto subgroup_words = [] consteval -> auto {
    if constexpr (
      fiat::supports_subgroup_collective(Stage::skeleton) &&
      Stage::schedule.collective != fiat::collective_method::workgroup)
    {
      return fiat::compile<
        Element,
        Stage,
        fiat::collective_method::subgroup,
        Stage::schedule.scan.value_or(fiat::scan_method::reduce_then_scan)
      >(Stage {});
    }
    else
    {
      return std::array<std::uint32_t, 0UZ> {};
    }
  }();
  static constexpr auto chained_words = [] consteval -> auto {
    if constexpr (
      sizeof(Element) == sizeof(std::uint32_t) &&
      fiat::supports_chained_scan(Stage::skeleton) &&
      !Stage::schedule.scan.has_value())
    {
      return fiat::compile<
        Element,
        Stage,
        fiat::collective_method::workgroup,
        fiat::scan_method::chained_scan
      >(Stage {});
    }
    else
    {
      return std::array<std::uint32_t, 0UZ> {};
    }
  }();
  static constexpr auto chained_subgroup_words = [] consteval -> auto {
    if constexpr (
      sizeof(Element) == sizeof(std::uint32_t) &&
      fiat::supports_chained_scan(Stage::skeleton) &&
      !Stage::schedule.scan.has_value() &&
      Stage::schedule.collective != fiat::collective_method::workgroup)
    {
      return fiat::compile<
        Element,
        Stage,
        fiat::collective_method::subgroup,
        fiat::scan_method::chained_scan
      >(Stage {});
    }
    else
    {
      return std::array<std::uint32_t, 0UZ> {};
    }
  }();
  static constexpr auto per_element_epilogue_words = [] consteval -> auto {
    if constexpr (
      requires {
        Stage::skeleton;
        Stage::input_type;
      } && requires { Stage::splices; })
    {
      if constexpr (
        Stage::skeleton == fiat::skeleton_kind::contract &&
        std::same_as<typename Stage::input_type, fiat::float16> &&
        std::tuple_size_v<typename Stage::splices> != 0UZ)
      {
        return fiat::compile<
          Element,
          Stage,
          fiat::collective_method::workgroup,
          fiat::scan_method::reduce_then_scan,
          fiat::cooperative_epilogue_path::per_element
        >(Stage {});
      }
    }
    return std::array<std::uint32_t, 0UZ> {};
  }();
  static constexpr std::array entries =
    []<std::size_t... Index>(std::index_sequence<Index...>) {
      return std::array<std::string_view, sizeof...(Index)> {
        Stage::dispatches[ Index ].entry...,
      };
    }(std::make_index_sequence<Stage::dispatches.size()> {});
  static constexpr std::size_t push_size {
    fiat::skeleton_push_of<Stage, Element>.size(),
  };
};

template<fiat::soa_element Element, class Operation>
struct kernel_traits<Element, fiat::foreach_stage<Operation>>
{
  static constexpr auto words =
    fiat::compile<Element>(fiat::foreach_stage<Operation> {});
  static constexpr std::array  entries {fiat::foreach_entry};
  static constexpr std::size_t push_size {sizeof(fiat::detail::foreach_push)};
};

#if defined(__cpp_impl_reflection)

template<fiat::soa_element Element>
void
transpose_to_soa_bytes(
  std::span<const Element> host, std::span<std::byte> staging)
{
  const auto            count = static_cast<std::uint32_t>(host.size());
  std::size_t           leaf_index {};
  static constexpr auto members = std::define_static_array(
    std::meta::nonstatic_data_members_of(
      ^^Element, std::meta::access_context::unchecked()));
  template for (constexpr auto member : members)
  {
    using leaf_type = [:std::meta::type_of(member):];
    static_assert(fiat::scalar<leaf_type>);
    const auto byte_offset = static_cast<std::size_t>(
      fiat::detail::region_offset<Element>(count, leaf_index));
    for (auto element_index : std::views::indices(count))
    {
      const leaf_type value = host[ element_index ].[:member:];
      std::memcpy(
        staging.data() +
          byte_offset +
          static_cast<std::size_t>(element_index) * sizeof(leaf_type),
        &value,
        sizeof(leaf_type));
    }
    ++leaf_index;
  }
}

template<fiat::soa_element Element>
void
transpose_from_soa_bytes(
  std::span<const std::byte> staging, std::span<Element> host)
{
  const auto            count = static_cast<std::uint32_t>(host.size());
  std::size_t           leaf_index {};
  static constexpr auto members = std::define_static_array(
    std::meta::nonstatic_data_members_of(
      ^^Element, std::meta::access_context::unchecked()));
  template for (constexpr auto member : members)
  {
    using leaf_type = [:std::meta::type_of(member):];
    static_assert(fiat::scalar<leaf_type>);
    const auto byte_offset = static_cast<std::size_t>(
      fiat::detail::region_offset<Element>(count, leaf_index));
    for (auto element_index : std::views::indices(count))
    {
      leaf_type value {};
      std::memcpy(
        &value,
        staging.data() +
          byte_offset +
          static_cast<std::size_t>(element_index) * sizeof(leaf_type),
        sizeof(leaf_type));
      host[ element_index ].[:member:] = value;
    }
    ++leaf_index;
  }
}

#else

template<fiat::soa_element Element>
void
transpose_to_soa_bytes(std::span<const Element>, std::span<std::byte>)
{}

template<fiat::soa_element Element>
void
transpose_from_soa_bytes(std::span<const std::byte>, std::span<Element>)
{}

#endif

inline constexpr std::uint32_t shader_index_limit {
  std::numeric_limits<std::int32_t>::max(),
};
static_assert(
  std::uint64_t {shader_index_limit} + (1ULL << 21U) < (1ULL << 32U),
  "reduce and scan index arithmetic stays below 2^32 for every group size "
  "below 2^21");

template<class Tuple>
consteval
auto
tuple_contains_double() noexcept -> bool
{
  return []<class... Types>(std::type_identity<std::tuple<Types...>>) -> bool {
    return (std::same_as<Types, double> || ...);
  }(std::type_identity<Tuple> {});
}

template<class Tuple>
consteval
auto
tuple_contains_int64() noexcept -> bool
{
  return []<class... Types>(std::type_identity<std::tuple<Types...>>) -> bool {
    return (
      (std::same_as<Types, std::int64_t> ||
        std::same_as<Types, std::uint64_t>) ||
      ...);
  }(std::type_identity<Tuple> {});
}

template<class Element, class Stage>
consteval
auto
stage_needs_float64() noexcept -> bool
{
  using argument_tuple = std::remove_cvref_t<decltype(Stage::arguments)>;
  bool needed {tuple_contains_double<argument_tuple>()};
  if constexpr (fiat::scalar<Element>)
  {
    return needed || std::same_as<Element, double>;
  }
#if defined(__cpp_impl_reflection)
  else
  {
    template for (
      constexpr auto member : std::define_static_array(
        std::meta::nonstatic_data_members_of(
          ^^Element, std::meta::access_context::unchecked())))
    {
      using leaf_type = [:std::meta::type_of(member):];
      needed          = needed || std::same_as<leaf_type, double>;
    }
    return needed;
  }
#else
  return needed;
#endif
}

template<class Element, class Stage>
consteval
auto
stage_needs_int64() noexcept -> bool
{
  using argument_tuple = std::remove_cvref_t<decltype(Stage::arguments)>;
  bool needed {tuple_contains_int64<argument_tuple>()};
  if constexpr (fiat::scalar<Element>)
  {
    return needed ||
           std::same_as<Element, std::int64_t> ||
           std::same_as<Element, std::uint64_t>;
  }
#if defined(__cpp_impl_reflection)
  else
  {
    template for (
      constexpr auto member : std::define_static_array(
        std::meta::nonstatic_data_members_of(
          ^^Element, std::meta::access_context::unchecked())))
    {
      using leaf_type = [:std::meta::type_of(member):];
      needed =
        needed ||
        std::same_as<leaf_type, std::int64_t> ||
        std::same_as<leaf_type, std::uint64_t>;
    }
    return needed;
  }
#else
  return needed;
#endif
}

static_assert(
  covers(
    default_workspace_sizes,
    fiat::workspace_of<fiat::scan_stage<
      fiat::chain<>,
      fiat::plus,
      std::uint32_t,
      fiat::scan_mode::inclusive
    >>),
  "the default workspace covers every scan");
static_assert(
  covers(
    default_workspace_sizes,
    fiat::workspace_of<fiat::scan_stage<
      fiat::chain<>,
      fiat::plus,
      std::uint64_t,
      fiat::scan_mode::inclusive
    >>),
  "the default workspace covers 64-bit scans");

template<class Stage>
inline constexpr std::uint32_t buckets_of {};

template<class Stage>
  requires requires { Stage::buckets; }
inline constexpr std::uint32_t buckets_of<Stage> {Stage::buckets};

template<class Stage>
inline constexpr std::uint32_t companions_of {};

template<class Stage>
  requires requires { Stage::companions; }
inline constexpr std::uint32_t companions_of<Stage> {Stage::companions};

template<class Stage>
inline constexpr std::size_t input_count_of {1UZ};

template<class Stage>
  requires requires { Stage::input_count; }
inline constexpr std::size_t input_count_of<Stage> {Stage::input_count};

template<class Stage>
inline constexpr std::uint32_t items_of {};

template<class Stage>
  requires (fiat::supports_tiling(Stage::skeleton))
inline constexpr std::uint32_t items_of<Stage> {
  Stage::schedule.items_per_invocation,
};

export struct collective_selection
{
  fiat::collective_method method {fiat::collective_method::workgroup};
  vk::PipelineShaderStageCreateFlags stage_flags {};
};

export constexpr
auto
subgroup_slots(
  const compute_capabilities& capabilities, std::uint32_t group_size) noexcept
  -> std::uint32_t
{
  return capabilities.minimum_subgroup_size != 0U
           ? group_size / capabilities.minimum_subgroup_size
           : 0U;
}

export constexpr
auto
can_use_subgroup_collective(
  const compute_capabilities& capabilities,
  std::uint32_t               group_size,
  fiat::skeleton_kind         skeleton,
  std::uint32_t               buckets = 0U,
  fiat::scalar_kind element = fiat::scalar_kind::uint32) noexcept -> bool
{
  if (!fiat::supports_subgroup_collective(skeleton)) { return false; }
  const auto properties = fiat::properties_of(element);
  if (properties.bits == 64U)
  {
    const bool scalar_supported =
      properties.floating
        ? capabilities.shader_float64
        : capabilities.shader_int64;
    if (!scalar_supported) { return false; }
  }
  const bool uses_element_subgroup_ops =
    fiat::is_reduce_skeleton(skeleton) ||
    skeleton == fiat::skeleton_kind::inclusive_scan ||
    skeleton == fiat::skeleton_kind::exclusive_scan;
  if (
    properties.bits == 64U &&
    uses_element_subgroup_ops &&
    !capabilities.subgroup_extended_types)
  {
    return false;
  }
  const bool compute_subgroups =
    (capabilities.subgroup_stages & vk::ShaderStageFlagBits::eCompute) ==
    vk::ShaderStageFlagBits::eCompute;
  if (!compute_subgroups || !capabilities.subgroup_uniform_control_flow)
  {
    return false;
  }
  if (fiat::is_reduce_skeleton(skeleton))
  {
    constexpr vk::SubgroupFeatureFlags required {
      vk::SubgroupFeatureFlagBits::eBasic |
      vk::SubgroupFeatureFlagBits::eShuffle
    };
    return (capabilities.subgroup_operations & required) == required &&
           capabilities.compute_full_subgroups &&
           capabilities.maximum_subgroup_size != 0U &&
           group_size != 0U &&
           (group_size % capabilities.maximum_subgroup_size) == 0U;
  }
  if (
    skeleton == fiat::skeleton_kind::inclusive_scan ||
    skeleton == fiat::skeleton_kind::exclusive_scan)
  {
    constexpr vk::SubgroupFeatureFlags required {
      vk::SubgroupFeatureFlagBits::eBasic |
      vk::SubgroupFeatureFlagBits::eShuffle |
      vk::SubgroupFeatureFlagBits::eShuffleRelative
    };
    return (capabilities.subgroup_operations & required) == required &&
           capabilities.compute_full_subgroups &&
           capabilities.maximum_subgroup_size != 0U &&
           group_size != 0U &&
           (group_size % capabilities.maximum_subgroup_size) == 0U;
  }
  if (skeleton == fiat::skeleton_kind::compact)
  {
    constexpr vk::SubgroupFeatureFlags required {
      vk::SubgroupFeatureFlagBits::eBasic |
      vk::SubgroupFeatureFlagBits::eBallot |
      vk::SubgroupFeatureFlagBits::eShuffle |
      vk::SubgroupFeatureFlagBits::eShuffleRelative
    };
    return (capabilities.subgroup_operations & required) == required &&
           capabilities.compute_full_subgroups &&
           capabilities.maximum_subgroup_size != 0U &&
           group_size != 0U &&
           (group_size % capabilities.maximum_subgroup_size) == 0U;
  }
  if (skeleton == fiat::skeleton_kind::stable_scatter)
  {
    constexpr vk::SubgroupFeatureFlags required {
      vk::SubgroupFeatureFlagBits::eBasic | vk::SubgroupFeatureFlagBits::eBallot,
    };
    const std::uint64_t shared_bytes {
      std::uint64_t {subgroup_slots(capabilities, group_size)} *
        buckets *
        sizeof(std::uint32_t),
    };

    return (capabilities.subgroup_operations & required) == required &&
           capabilities.compute_full_subgroups &&
           capabilities.maximum_subgroup_size != 0U &&
           group_size != 0U &&
           (group_size % capabilities.maximum_subgroup_size) == 0U &&
           shared_bytes != 0U &&
           shared_bytes <= capabilities.maximum_shared_memory_size;
  }
  constexpr vk::SubgroupFeatureFlags required {
    vk::SubgroupFeatureFlagBits::eBasic | vk::SubgroupFeatureFlagBits::eBallot,
  };
  return (capabilities.subgroup_operations & required) == required;
}

export constexpr
auto
select_collective_method(
  const compute_capabilities& capabilities,
  std::uint32_t               group_size,
  fiat::skeleton_kind         skeleton,
  std::uint32_t               buckets = 0U,
  fiat::scalar_kind           element = fiat::scalar_kind::uint32) noexcept
  -> fiat::collective_method
{
  return can_use_subgroup_collective(
           capabilities, group_size, skeleton, buckets, element)
           ? fiat::collective_method::subgroup
           : fiat::collective_method::workgroup;
}

export constexpr
auto
resolve_collective_selection(
  const compute_capabilities&            capabilities,
  std::uint32_t                          group_size,
  fiat::skeleton_kind                    skeleton,
  std::uint32_t                          buckets,
  std::optional<fiat::collective_method> requested,
  fiat::scalar_kind element = fiat::scalar_kind::uint32) noexcept
  -> std::expected<collective_selection, error_t>
{
  const fiat::collective_method chosen =
    requested.value_or(select_collective_method(
      capabilities, group_size, skeleton, buckets, element));
  if (chosen == fiat::collective_method::workgroup)
  {
    return collective_selection {
      .method = fiat::collective_method::workgroup,
      .stage_flags {},
    };
  }
  if (!can_use_subgroup_collective(
        capabilities, group_size, skeleton, buckets, element))
  {
    return std::unexpected {
      make_app_error(app_error_code::feature_not_supported),
    };
  }
  const bool needs_full_subgroups =
    fiat::is_reduce_skeleton(skeleton) ||
    skeleton == fiat::skeleton_kind::inclusive_scan ||
    skeleton == fiat::skeleton_kind::exclusive_scan ||
    skeleton == fiat::skeleton_kind::stable_scatter ||
    skeleton == fiat::skeleton_kind::compact;
  return collective_selection {
    .method = fiat::collective_method::subgroup,
    .stage_flags =
      needs_full_subgroups
        ? vk::PipelineShaderStageCreateFlagBits::eRequireFullSubgroups
        : vk::PipelineShaderStageCreateFlags {},
  };
}

template<class Stage>
constexpr
auto
slots_of(const compute_capabilities& capabilities, std::uint32_t group_size)
  -> std::uint32_t
{
  if constexpr (requires { Stage::skeleton; })
  {
    if constexpr (Stage::skeleton == fiat::skeleton_kind::stable_scatter)
    {
      return subgroup_slots(capabilities, group_size);
    }
  }
  return 0U;
}

template<class Stage>
inline constexpr std::optional<fiat::collective_method>
  collective_request_of {};

template<class Stage>
  requires requires { Stage::schedule.collective; }
inline constexpr std::optional<fiat::collective_method>
  collective_request_of<Stage> {Stage::schedule.collective};

template<class Stage>
inline constexpr std::optional<fiat::scan_method> scan_request_of {};

template<class Stage>
  requires requires { Stage::schedule.scan; }
inline constexpr std::optional<fiat::scan_method> scan_request_of<Stage> {
  Stage::schedule.scan
};

struct cached_kernel
{
  std::string_view                       entry {};
  std::span<const std::uint32_t>         words {};
  std::array<std::uint32_t, 7UZ>         specialization {};
  std::optional<fiat::collective_method> collective {};
  std::optional<fiat::scan_method>       scan {};
  compute_pipeline                       pipeline {};
};

export class context
{
public:
  [[nodiscard]]
  static
  auto
  create(context_create_info create_info) -> std::expected<context, error_t>
  {
    const auto extensions =
      create_info.enable_validation
        ? std::span {validation_extensions}
        : std::span<const char* const> {};
    const auto layers =
      create_info.enable_validation
        ? std::span {validation_layers}
        : std::span<const char* const> {};

    return instance_context::create(
      {
        .app_info =
          {
            .pApplicationName = create_info.name.c_str(),
            .apiVersion       = vk::ApiVersion14,
          },
        .extensions        = extensions,
        .layers            = layers,
        .enable_validation = create_info.enable_validation,
        .diagnostics       = create_info.diagnostics,
      })
      .and_then(
        [ & ](instance_context&& instance) -> std::expected<context, error_t> {
          return assemble(std::move(instance), std::move(create_info));
        });
  }

  template<class Element, class Stage, std::size_t EntryIndex = 0UZ>
    requires fiat::scalar<Element> || fiat::soa_element<Element>
  [[nodiscard]]
  auto
  kernel(std::optional<fiat::scan_method> effective_scan = std::nullopt)
    -> std::expected<std::reference_wrapper<const compute_pipeline>, error_t>
  {
    using traits = kernel_traits<Element, Stage>;
    static_assert(
      EntryIndex < traits::entries.size(),
      "this kernel has no entry point with that index");
    constexpr std::optional<fiat::scan_method> scan_request =
      scan_request_of<Stage>;
    const fiat::scan_method resolved_scan = [ & ] -> fiat::scan_method {
      if constexpr (requires { Stage::skeleton; })
      {
        if constexpr (fiat::supports_chained_scan(Stage::skeleton))
        {
          return effective_scan.value_or(
            scan_request.value_or(select_scan_method(
              device_.selected_capabilities(),
              Stage::schedule.items_per_invocation,
              sizeof(Element))));
        }
      }
      return fiat::scan_method::reduce_then_scan;
    }();
    if constexpr (fiat::scalar<Element>)
    {
      if (
        resolved_scan == fiat::scan_method::chained_scan &&
        sizeof(Element) != sizeof(std::uint32_t))
      {
        return std::unexpected {
          make_app_error(app_error_code::unsupported_operation),
        };
      }
    }
    constexpr cstring_view stage_entry {traits::entries[ EntryIndex ]};
    constexpr cstring_view chained_entry {fiat::chained_scan_entry};
    const cstring_view     entry_name =
      resolved_scan == fiat::scan_method::chained_scan
        ? chained_entry
        : stage_entry;
    const std::string_view entry {entry_name.data(), entry_name.size()};
    constexpr std::optional<fiat::collective_method> collective =
      collective_request_of<Stage>;
    std::uint32_t group_size = stage_group_size<Stage>(group_size_);
    std::optional<cooperative_matrix_tile> cooperative_tile {};
    if constexpr (requires { Stage::skeleton; } && fiat::scalar<Element>)
    {
      if constexpr (Stage::skeleton == fiat::skeleton_kind::contract)
      {
        if constexpr (std::same_as<typename Stage::input_type, fiat::float16>)
        {
          cooperative_tile = choose_cooperative_matrix_tile(capabilities());
          if (!cooperative_tile)
          {
            return std::unexpected {
              make_app_error(app_error_code::feature_not_supported),
            };
          }

          group_size = capabilities().subgroup_size;
        }
      }
    }

    if (group_size > capabilities().maximum_workgroup_size[ 0 ])
    {
      return std::unexpected {
        make_app_error(app_error_code::feature_not_supported),
      };
    }
    constexpr std::uint32_t group_size_y = [] -> std::uint32_t {
      if constexpr (requires { Stage::schedule.group_size_y; })
      {
        return Stage::schedule.group_size_y;
      }
      else
      {
        return 1U;
      }
    }();
    if (
      std::uint64_t {group_size} * group_size_y >
      capabilities().maximum_workgroup_invocations)
    {
      return std::unexpected {
        make_app_error(app_error_code::feature_not_supported),
      };
    }

    collective_selection selection {};
    if constexpr (requires { traits::subgroup_words; })
    {
      const auto resolved = resolve_collective_selection(
        capabilities(),
        group_size,
        Stage::skeleton,
        buckets_of<Stage>,
        collective,
        fiat::kind_of<Element>);
      if (!resolved) { return std::unexpected {resolved.error()}; }
      selection = *resolved;
    }
    const auto module_words = [ & ] -> std::span<const std::uint32_t> {
      if constexpr (requires { traits::subgroup_words; })
      {
        if constexpr (
          sizeof(Element) == sizeof(std::uint32_t) &&
          fiat::supports_chained_scan(Stage::skeleton))
        {
          if (
            resolved_scan == fiat::scan_method::chained_scan &&
            !scan_request.has_value())
          {
            return selection.method == fiat::collective_method::subgroup
                     ? std::span<
                         const std::uint32_t
                       > {traits::chained_subgroup_words}
                     : std::span<const std::uint32_t> {traits::chained_words};
          }
        }
        if (selection.method == fiat::collective_method::subgroup)
        {
          return traits::subgroup_words;
        }
      }
      if constexpr (requires { traits::per_element_epilogue_words; })
      {
        if (
          !traits::per_element_epilogue_words.empty() &&
          capabilities().cooperative_matrix_per_element_operations)
        {
          return std::span<const std::uint32_t> {
            traits::per_element_epilogue_words,
          };
        }
      }
      return traits::words;
    }();

    if (cooperative_tile)
    {
      selection.stage_flags =
        vk::PipelineShaderStageCreateFlagBits::eRequireFullSubgroups;
    }

    const bool uses_lookback = [ & ] -> bool {
      if (resolved_scan == fiat::scan_method::chained_scan) { return true; }
      if constexpr (requires { Stage::skeleton; })
      {
        return Stage::skeleton == fiat::skeleton_kind::compact;
      }
      return false;
    }();
    const std::uint32_t spin_limit =
      uses_lookback
        ? device_.selected_capabilities().chained_scan_spin_limit
        : 0U;
    const std::array<std::uint32_t, 7UZ> specialization_values {
      group_size,
      buckets_of<Stage>,
      companions_of<Stage>,
      items_of<Stage>,
      slots_of<Stage>(capabilities(), group_size),
      spin_limit,
      group_size_y,
    };

    const auto found = std::ranges::find_if(
      kernels_, [ & ](const cached_kernel& cached) -> bool {
        return cached.words.data() == module_words.data() &&
               cached.words.size() == module_words.size() &&
               cached.entry == entry &&
               cached.specialization == specialization_values &&
               cached.collective == collective &&
               cached.scan == scan_request;
      });
    if (found != kernels_.end()) { return std::cref(found->pipeline); }

    if constexpr (stage_needs_float64<Element, Stage>())
    {
      if (!capabilities().shader_float64)
      {
        return std::unexpected {
          make_app_error(app_error_code::feature_not_supported),
        };
      }
    }
    if constexpr (stage_needs_int64<Element, Stage>())
    {
      if (!capabilities().shader_int64)
      {
        return std::unexpected {
          make_app_error(app_error_code::feature_not_supported),
        };
      }
    }

    std::array<specialization_constant, 10UZ> specialization_entries {
      specialization_constant {
        .id    = fiat::group_size_constant_id,
        .value = specialization_values[ fiat::group_size_constant_id ],
      },
    };
    std::size_t specialization_count {1UZ};
    if constexpr (buckets_of<Stage> != 0U)
    {
      specialization_entries[ specialization_count ] = {
        .id    = fiat::buckets_constant_id,
        .value = specialization_values[ fiat::buckets_constant_id ],
      };
      ++specialization_count;
    }
    if constexpr (companions_of<Stage> != 0U)
    {
      specialization_entries[ specialization_count ] = {
        .id    = fiat::companions_constant_id,
        .value = specialization_values[ fiat::companions_constant_id ],
      };
      ++specialization_count;
    }
    if constexpr (items_of<Stage> != 0U)
    {
      specialization_entries[ specialization_count ] = {
        .id    = fiat::items_constant_id,
        .value = specialization_values[ fiat::items_constant_id ],
      };
      ++specialization_count;
    }
    if (
      selection.method == fiat::collective_method::subgroup &&
      specialization_values[ fiat::subgroup_slots_constant_id ] != 0U)
    {
      specialization_entries[ specialization_count ] = {
        .id    = fiat::subgroup_slots_constant_id,
        .value = specialization_values[ fiat::subgroup_slots_constant_id ],
      };
      ++specialization_count;
    }
    if (uses_lookback)
    {
      specialization_entries[ specialization_count ] = {
        .id    = fiat::spin_limit_constant_id,
        .value = specialization_values[ fiat::spin_limit_constant_id ],
      };
      ++specialization_count;
    }
    if constexpr (requires { Stage::skeleton; })
    {
      if constexpr (Stage::skeleton == fiat::skeleton_kind::stencil)
      {
        specialization_entries[ specialization_count ] = {
          .id    = fiat::stencil_group_size_y_constant_id,
          .value = Stage::schedule.group_size_y,
        };
        ++specialization_count;
      }
    }

    if (cooperative_tile)
    {
      specialization_entries[ specialization_count ] = {
        .id    = fiat::contract_tile_rows_constant_id,
        .value = cooperative_tile->rows,
      };
      ++specialization_count;
      specialization_entries[ specialization_count ] = {
        .id    = fiat::contract_tile_columns_constant_id,
        .value = cooperative_tile->columns,
      };
      ++specialization_count;
      specialization_entries[ specialization_count ] = {
        .id    = fiat::contract_tile_inner_constant_id,
        .value = cooperative_tile->inner,
      };
      ++specialization_count;
    }

    const auto specialization =
      std::span<const specialization_constant> {specialization_entries}.first(
        specialization_count);

    return make_compute_pipeline(
      device_.device(),
      {
        .push_constant_size = static_cast<std::uint32_t>(traits::push_size),
      },
      {
        .words          = module_words,
        .entry          = entry_name,
        .specialization = specialization,
        .stage_flags    = selection.stage_flags,
      },
      cache_.get(),
      diagnostics_)
      .transform(
        [ & ](compute_pipeline&& created)
          -> std::reference_wrapper<const compute_pipeline> {
          kernels_.push_back({
            .entry          = entry_name,
            .words          = module_words,
            .specialization = specialization_values,
            .collective     = collective,
            .scan           = scan_request,
            .pipeline       = std::move(created),
          });
          return std::cref(kernels_.back().pipeline);
        });
  }

  [[nodiscard]]
  auto
  kernel_count() const noexcept -> std::size_t
  { return kernels_.size(); }

  template<class Range>
  [[nodiscard]]
  auto
  upload(Range&& elements) -> std::expected<
    device_array<std::remove_cvref_t<std::ranges::range_value_t<Range>>>,
    error_t
  >
    requires (
      std::ranges::contiguous_range<Range> &&
      fiat::scalar<std::remove_cvref_t<std::ranges::range_value_t<Range>>> &&
      !std::same_as<
        std::remove_cvref_t<Range>,
        std::span<const std::remove_cvref_t<std::ranges::range_value_t<Range>>>
      >)
  {
    using element = std::remove_cvref_t<std::ranges::range_value_t<Range>>;
    return upload<element>(std::span<const element> {
      std::ranges::data(elements),
      std::ranges::size(elements),
    });
  }

  template<fiat::scalar Element>
  [[nodiscard]]
  auto
  upload(std::span<const Element> elements)
    -> std::expected<device_array<Element>, error_t>
  {
    const auto count = try_narrow<std::uint32_t>(elements.size());
    if (!count || *count == 0U || *count > maximum_element_count<Element>())
    {
      return std::unexpected {make_app_error(app_error_code::invalid_count)};
    }
    return upload_device_local_buffer(
      buffer_upload_create_info_for<buffer_kind::device_address> {
        .device = device_,
        .pool   = pool_,
        .bytes  = std::as_bytes(elements),
      })
      .transform([ & ](device_address_buffer&& buffer) -> device_array<Element> {
        return device_array<Element> {std::move(buffer), *count};
      });
  }

  template<fiat::soa_element Element>
  [[nodiscard]]
  auto
  upload_soa([[maybe_unused]] std::span<const Element> host)
    -> std::expected<soa_array<Element>, error_t>
  {
#if !defined(__cpp_impl_reflection)
    return std::unexpected {make_app_error(app_error_code::invalid_data_size)};
#else
    const auto count = try_narrow<std::uint32_t>(host.size());
    if (
      !count ||
      *count == 0U ||
      *count > shader_index_limit ||
      fiat::detail::soa_bytes<Element>(*count) >
        capabilities().maximum_buffer_size)
    {
      return std::unexpected {make_app_error(app_error_code::invalid_count)};
    }
    const auto byte_count = fiat::detail::soa_bytes<Element>(*count);
    std::vector<std::byte> staging(static_cast<std::size_t>(byte_count));
    transpose_to_soa_bytes<Element>(host, staging);
    return upload_device_local_buffer(
      buffer_upload_create_info_for<buffer_kind::device_address> {
        .device = device_,
        .pool   = pool_,
        .bytes  = std::span {staging},
      })
      .transform(
        [ count ](device_address_buffer&& buffer) -> soa_array<Element> {
          return soa_array<Element> {std::move(buffer), *count};
        });
#endif
  }

  template<fiat::scalar Element>
  [[nodiscard]]
  auto
  allocate(std::uint32_t count) -> std::expected<device_array<Element>, error_t>
  {
    if (count == 0U || count > maximum_element_count<Element>())
    {
      return std::unexpected {make_app_error(app_error_code::invalid_count)};
    }
    return device_address_buffer::create<Element>(device_.allocator(), count)
      .transform(
        [ count ](device_address_buffer&& buffer) -> device_array<Element> {
          return device_array<Element> {std::move(buffer), count};
        });
  }

  template<fiat::scalar Element>
  [[nodiscard]]
  auto
  download(device_array<Element>& array)
    -> std::expected<std::vector<Element>, error_t>
  {
    return download_device_local_buffer_and_join(
      {
        .device = device_,
        .pool   = pool_,
        .source = array.buffer().buffer(),
        .size   = array.size_bytes(),
      })
      .and_then(
        [ & ](readback_buffer&& readback)
          -> std::expected<std::vector<Element>, error_t> {
          std::vector<Element> elements(array.size());
          return readback.copy_mapped_into(std::span {elements})
            .transform([ & ] -> std::vector<Element> {
              return std::move(elements);
            });
        });
  }

  template<fiat::soa_element Element>
  [[nodiscard]]
  auto
  download_soa([[maybe_unused]] soa_array<Element>& array)
    -> std::expected<std::vector<Element>, error_t>
  {
#if !defined(__cpp_impl_reflection)
    return std::unexpected {make_app_error(app_error_code::invalid_data_size)};
#else
    return download_device_local_buffer_and_join(
      {
        .device = device_,
        .pool   = pool_,
        .source = array.buffer().buffer(),
        .size   = array.buffer().size(),
      })
      .and_then(
        [ & ](readback_buffer&& readback)
          -> std::expected<std::vector<Element>, error_t> {
          std::vector<std::byte> staging(
            static_cast<std::size_t>(
              fiat::detail::soa_bytes<Element>(array.size())));
          return readback.copy_mapped_into(std::span {staging})
            .transform([ & ] -> std::vector<Element> {
              std::vector<Element> host(array.size());
              transpose_from_soa_bytes<Element>(staging, host);
              return host;
            });
        });
#endif
  }

  [[nodiscard]]
  auto
  save_pipeline_cache() const -> std::expected<void, error_t>
  {
    if (pipeline_cache_path_.empty()) { return {}; }
    return cache_.data().and_then(
      [ & ](std::vector<std::uint8_t>&& bytes) -> std::expected<void, error_t> {
        return save_pipeline_cache_file(
          pipeline_cache_path_, std::as_bytes(std::span {bytes}));
      });
  }

  [[nodiscard]]
  auto
  device(this auto&& self) -> decltype(auto)
  { return std::forward_like<decltype(self)>(self.device_); }

  [[nodiscard]]
  auto
  pool(this auto&& self) -> decltype(auto)
  { return std::forward_like<decltype(self)>(self.pool_); }

  [[nodiscard]]
  auto
  group_size() const noexcept -> std::uint32_t
  { return group_size_; }

  [[nodiscard]]
  auto
  capabilities() const noexcept -> const compute_capabilities&
  { return device_.selected_capabilities().compute; }

  [[nodiscard]]
  auto
  max_group_count() const noexcept -> std::uint32_t
  { return max_group_count_; }

  template<fiat::scalar Element>
  [[nodiscard]]
  auto
  maximum_element_count() const noexcept -> std::uint32_t
  {
    return narrow<std::uint32_t>(std::min<vk::DeviceSize>(
      shader_index_limit,
      capabilities().maximum_buffer_size / sizeof(Element)));
  }

  [[nodiscard]]
  auto
  allocate_workspace(
    const workspace_sizes& sizes, not_zero_initialized_t = not_zero_initialized)
    -> std::expected<workspace, error_t>
  {
    const auto bytes = workspace_bytes(sizes);
    if (bytes == 0U || bytes > capabilities().maximum_buffer_size)
    {
      return std::unexpected {make_app_error(app_error_code::invalid_count)};
    }
    return create_workspace(device_, pool_, sizes, false);
  }

  [[nodiscard]]
  auto
  allocate_workspace(const workspace_sizes& sizes, zero_initialized_t)
    -> std::expected<workspace, error_t>
  {
    const auto bytes = workspace_bytes(sizes);
    if (bytes == 0U || bytes > capabilities().maximum_buffer_size)
    {
      return std::unexpected {make_app_error(app_error_code::invalid_count)};
    }
    return create_workspace(device_, pool_, sizes, true);
  }

  [[nodiscard]]
  auto
  default_workspace(this auto&& self) -> decltype(auto)
  { return std::forward_like<decltype(self)>(self.default_workspace_); }

  [[nodiscard]]
  auto
  reduce_readback(this auto&& self) -> decltype(auto)
  { return std::forward_like<decltype(self)>(self.reduce_readback_); }

  [[nodiscard]]
  auto
  timestamps(this auto&& self) -> decltype(auto)
  { return std::forward_like<decltype(self)>(self.timestamps_); }

private:
  static constexpr std::array validation_extensions {
    vk::EXTDebugUtilsExtensionName,
  };
  static constexpr std::array validation_layers {
    "VK_LAYER_KHRONOS_validation",
  };
  static constexpr std::array profiles {
    device_profile {
      .name = "vkpp-gpu",
      .features =
        {
          .synchronization2                 = capability_requirement::required,
          .buffer_device_address            = capability_requirement::required,
          .maintenance4                     = capability_requirement::required,
          .maintenance9                     = capability_requirement::preferred,
          .vulkan_memory_model              = capability_requirement::required,
          .zero_initialize_workgroup_memory = capability_requirement::required,
          .subgroup_size_control            = capability_requirement::preferred,
          .subgroup_extended_types          = capability_requirement::preferred,
          .subgroup_uniform_control_flow    = capability_requirement::preferred,
          .maximal_reconvergence            = capability_requirement::preferred,
          .subgroup_partitioned             = capability_requirement::preferred,
          .cooperative_matrix               = capability_requirement::preferred,
          .cooperative_matrix_per_element_operations =
            capability_requirement::preferred,
          .integer_dot_product              = capability_requirement::preferred,
          .int64_atomics                    = capability_requirement::preferred,
          .float_atomics                    = capability_requirement::preferred,
          .workgroup_memory_explicit_layout = capability_requirement::preferred,
          .float64                          = capability_requirement::preferred,
          .float16                          = capability_requirement::preferred,
          .storage_buffer_16_bit_access     = capability_requirement::preferred,
        },
      .scan_method = scan_method_preference::chained_scan,
    },
  };

  context(
    instance_context&&                instance,
    device_context&&                  device,
    command_pool&&                    pool,
    pipeline_cache&&                  cache,
    std::optional<diagnostic_buffer&> diagnostics,
    std::uint32_t                     group_size,
    std::uint32_t                     max_group_count,
    std::filesystem::path             pipeline_cache_path,
    workspace&&                       default_workspace,
    readback_buffer&&                 reduce_readback,
    timestamp_ring&&                  timestamps)
  : instance_ {std::move(instance)},
    device_ {std::move(device)},
    pool_ {std::move(pool)},
    cache_ {std::move(cache)},
    diagnostics_ {diagnostics},
    group_size_ {group_size},
    max_group_count_ {max_group_count},
    pipeline_cache_path_ {std::move(pipeline_cache_path)},
    default_workspace_ {std::move(default_workspace)},
    reduce_readback_ {std::move(reduce_readback)},
    timestamps_ {std::move(timestamps)}
  {}

  [[nodiscard]]
  static
  auto
  create_cache(const device_context& device, const std::filesystem::path& path)
    -> std::expected<pipeline_cache, error_t>
  {
    if (path.empty()) { return pipeline_cache::create(device.device()); }
    return load_pipeline_cache_file(path).and_then(
      [ & ](std::vector<std::byte>&& bytes)
        -> std::expected<pipeline_cache, error_t> {
        const bool matches = pipeline_cache_header_matches(
          bytes, device.physical_device().getProperties());
        return pipeline_cache::create(
          device.device(),
          matches ? std::span {bytes} : std::span<const std::byte> {});
      });
  }

  [[nodiscard]]
  static
  auto
  create_workspace(
    device_context&        device,
    command_pool&          pool,
    const workspace_sizes& sizes,
    bool                   zero_initialize) -> std::expected<workspace, error_t>
  {
    const auto bytes = workspace_bytes(sizes);
    auto created     = [ & ] -> std::expected<device_address_buffer, error_t> {
      if (!zero_initialize)
      {
        return device_address_buffer::create(device.allocator(), bytes);
      }
      const std::vector<std::byte> zeros(static_cast<std::size_t>(bytes));
      return upload_device_local_buffer(
        buffer_upload_create_info_for<buffer_kind::device_address> {
          .device = device,
          .pool   = pool,
          .bytes  = std::span {zeros},
        });
    }();
    return std::move(created).and_then(
      [ & ](
        device_address_buffer&& buffer) -> std::expected<workspace, error_t> {
        const auto view = buffer.addressed_view(device);
        if (!view) { return std::unexpected {view.error()}; }
        return workspace {std::move(buffer), sizes, view->device_address()};
      });
  }

  [[nodiscard]]
  static
  auto
  assemble(instance_context&& instance, context_create_info create_info)
    -> std::expected<context, error_t>
  {
    auto device = device_context::create(
      instance,
      {
        .profiles        = profiles,
        .require_present = false,
      },
      create_info.diagnostics);
    if (!device) { return std::unexpected {device.error()}; }

    auto pool =
      command_pool::create(device->device(), device->graphics_qf_index());
    if (!pool) { return std::unexpected {pool.error()}; }

    auto cache = create_cache(*device, create_info.pipeline_cache_path);
    if (!cache) { return std::unexpected {cache.error()}; }

    const auto limits = device->physical_device().getProperties().limits;
    const auto clamped_group_size = std::clamp(
      create_info.group_size,
      1U,
      std::min(
        limits.maxComputeWorkGroupSize[ 0 ],
        limits.maxComputeWorkGroupInvocations));
    const auto group_size = std::bit_floor(clamped_group_size);

    auto default_workspace =
      create_workspace(*device, *pool, default_workspace_sizes, false);
    if (!default_workspace)
    {
      return std::unexpected {default_workspace.error()};
    }

    auto reduce_readback =
      readback_buffer::create(device->allocator(), sizeof(std::uint64_t));
    if (!reduce_readback) { return std::unexpected {reduce_readback.error()}; }

    const auto& capabilities = device->selected_capabilities().compute;
    if (
      capabilities.timestamp_period == 0.0F ||
      capabilities.timestamp_valid_bits == 0U)
    {
      return std::unexpected {
        make_app_error(app_error_code::feature_not_supported),
      };
    }
    auto timestamps = timestamp_ring::create_elapsed(
      device->device(),
      capabilities.timestamp_period,
      capabilities.timestamp_valid_bits,
      capabilities.maintenance9);
    if (!timestamps) { return std::unexpected {timestamps.error()}; }

    return context {
      std::move(instance),
      std::move(*device),
      std::move(*pool),
      std::move(*cache),
      create_info.diagnostics,
      group_size,
      limits.maxComputeWorkGroupCount[ 0 ],
      std::move(create_info.pipeline_cache_path),
      std::move(*default_workspace),
      std::move(*reduce_readback),
      std::move(*timestamps),
    };
  }

  instance_context                  instance_;
  device_context                    device_;
  command_pool                      pool_;
  pipeline_cache                    cache_;
  std::deque<cached_kernel>         kernels_ {};
  std::optional<diagnostic_buffer&> diagnostics_ {};
  std::uint32_t                     group_size_ {};
  std::uint32_t                     max_group_count_ {};
  std::filesystem::path             pipeline_cache_path_ {};
  workspace                         default_workspace_;
  readback_buffer                   reduce_readback_;
  timestamp_ring                    timestamps_;
};

inline constexpr std::string_view transform_mismatch {
  "this fiat::transform cannot run on this array: every runtime argument must "
  "have the array's element type, and the lambda must take (value, "
  "arguments...)",
};

inline constexpr std::string_view transform_with_mismatch {
  "this vkpp::gpu::transform_with cannot run on this array: the uniform "
  "element type must match the array element type, every further runtime "
  "argument must have that element type, and the lambda must take (value, "
  "uniform, arguments...)"
};

inline constexpr std::string_view zip_transform_mismatch {
  "this vkpp::gpu::zip_transform cannot run: pass the callable, then at least "
  "two device_arrays of one element type, then runtime arguments of that "
  "element type, and the callable must take (one value per array, arguments...)"
};

inline constexpr std::string_view foreach_mismatch {
  "this fiat::for_each cannot run on this soa_array: the callable must take "
  "(traced_struct<Element>&, runtime scalar arguments...) and every runtime "
  "argument must be a supported fiat::scalar"
};

inline constexpr std::string_view select_mismatch {
  "this vkpp::gpu::select cannot run on this array: the predicate must take "
  "(value, arguments...) and return fiat::value<bool>, and every runtime "
  "argument must have the array's element type"
};

template<std::size_t first_slot, class... Arguments>
[[nodiscard]]
constexpr
auto
pack_arguments(const std::tuple<Arguments...>& arguments)
  -> std::array<std::uint32_t, fiat::argument_capacity>
{
  static_assert(
    first_slot + fiat::argument_words<std::tuple<Arguments...>> <=
      fiat::argument_capacity,
    "runtime arguments exceed the push argument capacity");
  std::array<std::uint32_t, fiat::argument_capacity> words {};
  std::apply(
    [ & ](const Arguments&... argument) -> void {
      if constexpr (sizeof...(Arguments) != 0UZ)
      {
        std::size_t word_offset {first_slot};
        (write_argument_words(words, word_offset, argument), ...);
      }
    },
    arguments);
  return words;
}

template<fiat::scalar Element, class Computation>
[[nodiscard]]
auto
run_into_new_array(context& context, const Computation& computation)
  -> std::expected<device_array<Element>, error_t>
{
  return context.allocate<Element>(computation.source().size())
    .and_then(
      [ & ](device_array<Element>&& output)
        -> std::expected<device_array<Element>, error_t> {
        return run(context, computation, output)
          .transform([ & ] -> device_array<Element> {
            return std::move(output);
          });
      });
}

template<fiat::scalar Element>
[[nodiscard]]
auto
allocate_scalar(context& context)
  -> std::expected<device_scalar<Element>, error_t>
{
  auto buffer =
    device_address_buffer::create<Element>(context.device().allocator(), 1U);
  if (!buffer) { return std::unexpected {buffer.error()}; }

  auto view = buffer->template addressed_view<Element>(
    context.device(), 0UZ, sizeof(Element));
  if (!view) { return std::unexpected {view.error()}; }

  const auto address = view->device_address();
  return device_scalar<Element> {std::move(*buffer), address};
}

template<fiat::scalar Element>
void
record_result_copy(
  vk::raii::CommandBuffer&  command_buffer,
  vk::Buffer                source,
  vk::DeviceSize            source_offset,
  vk::Buffer                destination,
  const vk::MemoryBarrier2& after)
{
  record_barrier(command_buffer, compute_write_to_copy_read);
  const vk::BufferCopy region {
    .srcOffset = source_offset,
    .dstOffset = 0UZ,
    .size      = sizeof(Element),
  };
  command_buffer.copyBuffer(source, destination, region);
  record_barrier(command_buffer, after);
}

template<fiat::scalar Element>
[[nodiscard]]
auto
read_scalar(context& context) -> std::expected<Element, error_t>
{
  Element value {};
  return context.reduce_readback()
    .copy_mapped_into(std::span {&value, 1UZ})
    .transform([ & ] -> Element { return value; });
}

static_assert(
  fill_dispatch_push<float>(
    fiat::transform(fiat::multiplies {}, 3.0F) |
      fiat::transform(fiat::plus {}, 7.0F),
    {0x01'23'45'67'89'AB'CD'EFULL, 0xFE'DC'BA'98'76'54'32'10ULL},
    1'048'576U) ==
    dispatch_words {
      0x89'AB'CD'EFU,
      0x01'23'45'67U,
      0x76'54'32'10U,
      0xFE'DC'BA'98U,
      1'048'576U,
      0U,
      std::bit_cast<std::uint32_t>(3.0F),
      std::bit_cast<std::uint32_t>(7.0F),
    },
  "the generic dispatch push lays out the transform skeleton push block");

export template<fiat::scalar Element, fiat::archetype_stage<Element> Stage>
  requires (
    Stage::kind == fiat::stage_class::elementwise ||
    Stage::kind == fiat::stage_class::scan)
class array_pipeline
{
public:
  using argument_tuple = std::remove_cvref_t<decltype(Stage::arguments)>;

  explicit array_pipeline(const device_array<Element>& source, Stage stage)
  : source_ {source}, stage_ {std::move(stage)}
  {}

  [[nodiscard]]
  auto
  source() const noexcept -> const device_array<Element>&
  { return source_; }

  [[nodiscard]]
  auto
  stage() const noexcept -> const Stage&
  { return stage_; }

  [[nodiscard]]
  auto
  arguments() const noexcept -> const argument_tuple&
  { return stage_.arguments; }

private:
  const device_array<Element>& source_;
  Stage                        stage_;
};

export template<fiat::scalar Element, class Operation>
using transform_pipeline =
  array_pipeline<Element, fiat::transform_stage<Operation>>;

export
template<fiat::scalar Element, class Operation>
[[nodiscard]]
auto
operator |(
  const device_array<Element>& source, fiat::transform_stage<Operation> stage)
{
  if constexpr (!fiat::traceable<Operation, Element>)
  {
    static_assert(false, transform_mismatch);
  }
  else
  {
    return transform_pipeline<Element, Operation> {source, std::move(stage)};
  }
}

template<fiat::scalar Element, class Operation, class Fused>
[[nodiscard]]
auto
extend_transform_pipeline(
  const transform_pipeline<Element, Operation>& current,
  fiat::transform_stage<Fused>                  fused)
{
  if constexpr (!fiat::traceable<Fused, Element>)
  {
    static_assert(false, transform_mismatch);
  }
  else
  {
    return transform_pipeline<Element, Fused> {
      current.source(), std::move(fused)
    };
  }
}

export
template<fiat::scalar Element, class Operation, class Next>
[[nodiscard]]
auto
operator |(
  const transform_pipeline<Element, Operation>& current,
  fiat::transform_stage<Next>                   next)
{
  return extend_transform_pipeline(
    current,
    fiat::fuse(
      fiat::transform_stage<Operation> {.arguments = current.arguments()},
      std::move(next)));
}

export template<fiat::scalar Uniform, class Stage>
struct transform_with_stage
{
  const device_scalar<Uniform>& uniform;
  Stage                         stage;
};

export
template<fiat::scalar Uniform, class Operation, class... Arguments>
[[nodiscard]]
constexpr auto
transform_with(
  const device_scalar<Uniform>& uniform,
  Operation                     operation,
  Arguments... arguments)
{
  return transform_with_stage<
    Uniform,
    decltype(fiat::transform_with<Uniform>(operation, arguments...))
  > {
    .uniform = uniform,
    .stage   = fiat::transform_with<Uniform>(operation, arguments...),
  };
}

export template<fiat::scalar Element, fiat::scalar Uniform, class Stage>
class transform_with_pipeline
{
public:
  explicit transform_with_pipeline(
    const device_array<Element>&  source,
    const device_scalar<Uniform>& uniform,
    Stage                         stage)
  : source_ {source}, uniform_ {uniform}, stage_ {std::move(stage)}
  {}

  [[nodiscard]]
  auto
  source() const noexcept -> const device_array<Element>&
  { return source_; }

  [[nodiscard]]
  auto
  uniform() const noexcept -> const device_scalar<Uniform>&
  { return uniform_; }

  [[nodiscard]]
  auto
  stage() const noexcept -> const Stage&
  { return stage_; }

private:
  const device_array<Element>&  source_;
  const device_scalar<Uniform>& uniform_;
  Stage                         stage_;
};

export
template<fiat::scalar Element, fiat::scalar Uniform, class Operation>
[[nodiscard]]
auto
operator |(
  const device_array<Element>& source,
  transform_with_stage<Uniform, fiat::transform_with_stage<Uniform, Operation>>
    stage)
{
  if constexpr (!fiat::uniform_traceable<Operation, Element, Uniform>)
  {
    static_assert(false, transform_with_mismatch);
  }
  else
  {
    return transform_with_pipeline<
      Element,
      Uniform,
      fiat::transform_with_stage<Uniform, Operation>
    > {source, stage.uniform, std::move(stage.stage)};
  }
}

export
template<fiat::scalar Element, fiat::scalar Uniform, class Stage>
[[nodiscard]]
auto
record(
  vk::raii::CommandBuffer&                                command_buffer,
  context&                                                context,
  const transform_with_pipeline<Element, Uniform, Stage>& computation,
  device_array<Element>& output) -> std::expected<void, error_t>
{
  const std::uint32_t count = computation.source().size();
  if (output.size() != count)
  {
    return std::unexpected {make_app_error(app_error_code::invalid_data_size)};
  }

  const auto source_view =
    computation.source().addressed_view(context.device());
  if (!source_view) { return std::unexpected {source_view.error()}; }
  const auto output_view = output.addressed_view(context.device());
  if (!output_view) { return std::unexpected {output_view.error()}; }

  const port_addresses<Element, Stage> addresses {
    source_view->device_address(),
    output_view->device_address(),
    computation.uniform().address(),
  };
  return record_kernel<Element>(
    command_buffer, context, computation.stage(), addresses, count);
}

export
template<fiat::scalar Element, fiat::scalar Uniform, class Stage>
[[nodiscard]]
auto
run(
  context&                                                context,
  const transform_with_pipeline<Element, Uniform, Stage>& computation,
  device_array<Element>& output) -> std::expected<void, error_t>
{
  return submit_and_wait(
    context,
    [ & ](
      vk::raii::CommandBuffer& command_buffer) -> std::expected<void, error_t> {
      if (
        auto error = record(command_buffer, context, computation, output);
        !error)
      {
        return error;
      }
      record_barrier(command_buffer, compute_write_to_any_read);
      return {};
    });
}

export
template<fiat::scalar Element, fiat::scalar Uniform, class Stage>
[[nodiscard]]
auto
run(
  context&                                                context,
  const transform_with_pipeline<Element, Uniform, Stage>& computation)
  -> std::expected<device_array<Element>, error_t>
{ return run_into_new_array<Element>(context, computation); }

export template<fiat::scalar Element, class Stage>
class zip_transform_pipeline
{
public:
  using input_array = std::reference_wrapper<const device_array<Element>>;

  explicit zip_transform_pipeline(
    std::array<input_array, Stage::input_count> inputs, Stage stage)
  : inputs_ {inputs}, stage_ {std::move(stage)}
  {}

  [[nodiscard]]
  auto
  source() const noexcept -> const device_array<Element>&
  { return inputs_.front(); }

  [[nodiscard]]
  auto
  inputs() const noexcept -> const std::array<input_array, Stage::input_count>&
  { return inputs_; }

  [[nodiscard]]
  auto
  stage() const noexcept -> const Stage&
  { return stage_; }

private:
  std::array<input_array, Stage::input_count> inputs_;
  Stage                                       stage_;
};

template<class Operand>
inline constexpr bool is_device_array {false};

template<fiat::scalar Element>
inline constexpr bool is_device_array<device_array<Element>> {true};

template<fiat::scalar Element>
auto
array_element_of(const device_array<Element>&) -> std::type_identity<Element>;

template<class... Operands>
consteval
auto
leading_array_count() -> std::size_t
{
  constexpr std::array<bool, sizeof...(Operands)> flags {
    is_device_array<Operands>...,
  };
  return std::ranges::subrange {flags.begin(), std::ranges::find(flags, false)}
    .size();
}

template<
  class Callable,
  class Operands,
  std::size_t... Inputs,
  std::size_t... Arguments
>
[[nodiscard]]
auto
make_zip_transform_pipeline(
  Callable        callable,
  const Operands& operands,
  std::index_sequence<Inputs...>,
  std::index_sequence<Arguments...>)
{
  constexpr std::size_t input_count {sizeof...(Inputs)};
  using element =
    typename decltype(array_element_of(std::get<0UZ>(operands)))::type;
  using stage_type = decltype(fiat::zip_transform(
    std::cw<input_count>,
    callable,
    std::get<input_count + Arguments>(operands)...));

  if constexpr (
    !(std::same_as<
        std::remove_cvref_t<std::tuple_element_t<Inputs, Operands>>,
        device_array<element>
      > &&
      ...) ||
    !fiat::archetype_stage<stage_type, element>)
  {
    static_assert(false, zip_transform_mismatch);
  }
  else
  {
    return zip_transform_pipeline<element, stage_type> {
      {std::cref(std::get<Inputs>(operands))...},
      fiat::zip_transform(
        std::cw<input_count>,
        callable,
        std::get<input_count + Arguments>(operands)...),
    };
  }
}

export
template<class Callable, class... Operands>
[[nodiscard]]
auto
zip_transform(Callable callable, const Operands&... operands)
{
  constexpr std::size_t input_count {leading_array_count<Operands...>()};
  static_assert(
    input_count >= 2UZ &&
      (0UZ + ... + std::size_t {is_device_array<Operands>}) == input_count,
    zip_transform_mismatch);
  return make_zip_transform_pipeline(
    callable,
    std::forward_as_tuple(operands...),
    std::make_index_sequence<input_count> {},
    std::make_index_sequence<sizeof...(Operands) - input_count> {});
}

export
template<fiat::scalar Element, class Stage>
[[nodiscard]]
auto
record(
  vk::raii::CommandBuffer&                      command_buffer,
  context&                                      context,
  const zip_transform_pipeline<Element, Stage>& computation,
  device_array<Element>& output) -> std::expected<void, error_t>
{
  return std::apply(
    [ & ](const auto&... inputs) -> std::expected<void, error_t> {
      return record_kernel<Element>(
        command_buffer,
        context,
        computation.stage(),
        {},
        inputs.get()...,
        output);
    },
    computation.inputs());
}

export
template<fiat::scalar Element, class Stage>
[[nodiscard]]
auto
run(
  context&                                      context,
  const zip_transform_pipeline<Element, Stage>& computation,
  device_array<Element>& output) -> std::expected<void, error_t>
{
  return submit_and_wait(
    context,
    [ & ](
      vk::raii::CommandBuffer& command_buffer) -> std::expected<void, error_t> {
      if (
        auto error = record(command_buffer, context, computation, output);
        !error)
      {
        return error;
      }
      record_barrier(command_buffer, compute_write_to_any_read);
      return {};
    });
}

export
template<fiat::scalar Element, class Stage>
[[nodiscard]]
auto
run(context& context, const zip_transform_pipeline<Element, Stage>& computation)
  -> std::expected<device_array<Element>, error_t>
{ return run_into_new_array<Element>(context, computation); }

export template<fiat::soa_element Element, class Operation>
class foreach_pipeline
{
public:
  using argument_tuple = decltype(fiat::foreach_stage<Operation>::arguments);

  explicit foreach_pipeline(
    soa_array<Element>& buffer, argument_tuple arguments)
  : buffer_ {buffer}, arguments_ {std::move(arguments)}
  {}

  [[nodiscard]]
  auto
  buffer() const noexcept -> soa_array<Element>&
  { return buffer_; }

  [[nodiscard]]
  auto
  arguments() const noexcept -> const argument_tuple&
  { return arguments_; }

private:
  soa_array<Element>& buffer_;
  argument_tuple      arguments_;
};

export
template<fiat::soa_element Element, class Operation>
[[nodiscard]]
auto
operator |(soa_array<Element>& buffer, fiat::foreach_stage<Operation> stage)
{
  if constexpr (!fiat::foreach_traceable<Operation, Element>)
  {
    static_assert(false, foreach_mismatch);
  }
  else
  {
    return foreach_pipeline<Element, Operation> {
      buffer, std::move(stage.arguments)
    };
  }
}

export
template<fiat::soa_element Element, class Operation>
[[nodiscard]]
auto
record(
  vk::raii::CommandBuffer&                    command_buffer,
  context&                                    context,
  const foreach_pipeline<Element, Operation>& computation)
  -> std::expected<void, error_t>
{
  const auto count = computation.buffer().size();

  auto kernel = context.kernel<Element, fiat::foreach_stage<Operation>>();
  if (!kernel) { return std::unexpected {kernel.error()}; }

  auto base = computation.buffer().base_address(context.device());
  if (!base) { return std::unexpected {base.error()}; }

  const auto arguments = pack_arguments<0UZ>(computation.arguments());

  record_chunks(
    command_buffer,
    context,
    kernel->get(),
    count,
    context.group_size(),
    [ & ](std::uint32_t first) {
      return fiat::detail::foreach_push {
        .base      = *base,
        .unused    = 0U,
        .count     = count,
        .first     = first,
        .arguments = arguments,
      };
    });
  return {};
}

export
template<fiat::soa_element Element, class Operation>
[[nodiscard]]
auto
run(context& context, const foreach_pipeline<Element, Operation>& computation)
  -> std::expected<void, error_t>
{
  return submit_and_wait(
    context,
    [ & ](
      vk::raii::CommandBuffer& command_buffer) -> std::expected<void, error_t> {
      if (auto error = record(command_buffer, context, computation); !error)
      {
        return error;
      }
      record_barrier(command_buffer, compute_write_to_any_read);
      return {};
    });
}

inline constexpr std::string_view stage_mismatch {
  "this fiat sink or scan stage cannot run on this array: the map, the combine "
  "and every epilogue transform must trace on the array's element type, and "
  "the identity must have that type; a histogram needs an unsigned integer "
  "array"
};

export template<fiat::scalar Element, fiat::archetype_stage<Element> Stage>
  requires (Stage::kind == fiat::stage_class::sink)
class sink_pipeline
{
public:
  using input_array = std::reference_wrapper<const device_array<Element>>;

  explicit sink_pipeline(
    std::array<input_array, input_count_of<Stage>> inputs, Stage stage)
  : inputs_ {inputs}, stage_ {std::move(stage)}
  {}

  [[nodiscard]]
  auto
  source() const noexcept -> const device_array<Element>&
  { return inputs_.front(); }

  [[nodiscard]]
  auto
  inputs() const noexcept
    -> const std::array<input_array, input_count_of<Stage>>&
  { return inputs_; }

  [[nodiscard]]
  auto
  stage() const noexcept -> const Stage&
  { return stage_; }

private:
  std::array<input_array, input_count_of<Stage>> inputs_;
  Stage                                          stage_;
};

template<fiat::scalar Element, class Stage, class Inputs>
[[nodiscard]]
auto
make_sink_pipeline(const Inputs& inputs, Stage stage)
{
  if constexpr (!fiat::archetype_stage<Stage, Element>)
  {
    static_assert(false, stage_mismatch);
  }
  else
  {
    return sink_pipeline<Element, Stage> {inputs, std::move(stage)};
  }
}

export
template<fiat::scalar Element, class Stage>
  requires (
    Stage::kind == fiat::stage_class::sink ||
    Stage::kind == fiat::stage_class::scan)
[[nodiscard]]
auto
operator |(const device_array<Element>& source, Stage stage)
{
  if constexpr (!fiat::archetype_stage<Stage, Element>)
  {
    static_assert(false, stage_mismatch);
  }
  else if constexpr (Stage::kind == fiat::stage_class::sink)
  {
    return sink_pipeline<Element, Stage> {
      {std::cref(source)},
      std::move(stage),
    };
  }
  else
  {
    return array_pipeline<Element, Stage> {source, std::move(stage)};
  }
}

export
template<fiat::scalar Element, class Operation, class Next>
  requires (
    Next::kind == fiat::stage_class::sink ||
    Next::kind == fiat::stage_class::scan)
[[nodiscard]]
auto
operator |(const transform_pipeline<Element, Operation>& current, Next next)
{ return current.source() | (current.stage() | std::move(next)); }

export
template<fiat::scalar Element, class ZipStage, class Next>
  requires (
    Next::kind == fiat::stage_class::sink &&
    requires(ZipStage zip, Next next) { zip | next; })
[[nodiscard]]
auto
operator |(const zip_transform_pipeline<Element, ZipStage>& current, Next next)
{
  return make_sink_pipeline<Element>(
    current.inputs(), current.stage() | std::move(next));
}

export
template<fiat::scalar Element, class Stage, class Next>
[[nodiscard]]
auto
operator |(
  const sink_pipeline<Element, Stage>& current,
  fiat::transform_stage<Next>          next)
{
  return make_sink_pipeline<Element>(
    current.inputs(), current.stage() | std::move(next));
}

export
template<fiat::scalar Element, class Stage, class Next>
  requires (Stage::kind == fiat::stage_class::scan)
[[nodiscard]]
auto
operator |(
  const array_pipeline<Element, Stage>& current,
  fiat::transform_stage<Next>           next)
{ return current.source() | (current.stage() | std::move(next)); }

export
template<fiat::scalar Element, class Stage, fiat::collective_path Path>
  requires requires(Stage stage, Path path) { stage | path; }
[[nodiscard]]
auto
operator |(const sink_pipeline<Element, Stage>& current, Path path)
{
  return make_sink_pipeline<Element>(current.inputs(), current.stage() | path);
}

export
template<
  fiat::scalar Element,
  class Stage,
  fiat::histogram_dispatch_tag_type Tag
>
  requires requires(Stage stage, Tag tag) { stage | tag; }
[[nodiscard]]
auto
operator |(const sink_pipeline<Element, Stage>& current, Tag tag)
{ return make_sink_pipeline<Element>(current.inputs(), current.stage() | tag); }

export
template<fiat::scalar Element, class Stage, fiat::collective_path Path>
  requires (
    Stage::kind == fiat::stage_class::scan &&
    requires(Stage stage, Path path) { stage | path; })
[[nodiscard]]
auto
operator |(const array_pipeline<Element, Stage>& current, Path path)
{ return current.source() | (current.stage() | path); }

export
template<fiat::scalar Element, class Stage, fiat::scan_method Method>
  requires (
    Stage::kind == fiat::stage_class::scan &&
    requires(Stage stage, fiat::forced_scan_method_t<Method> tag) {
      stage | tag;
    })
[[nodiscard]]
auto
operator |(
  const array_pipeline<Element, Stage>& current,
  fiat::forced_scan_method_t<Method>    method)
{ return current.source() | (current.stage() | method); }

export
template<fiat::scalar Element, class Stage>
  requires (fiat::workspace_of<Stage>.region_count() == 0UZ)
[[nodiscard]]
auto
record(
  vk::raii::CommandBuffer&              command_buffer,
  context&                              context,
  const array_pipeline<Element, Stage>& computation,
  device_array<Element>&                output) -> std::expected<void, error_t>
{
  return record_kernel<Element>(
    command_buffer,
    context,
    computation.stage(),
    {},
    computation.source(),
    output);
}

export
template<fiat::scalar Element, class Stage>
[[nodiscard]]
auto
record(
  vk::raii::CommandBuffer&              command_buffer,
  context&                              context,
  const array_pipeline<Element, Stage>& computation,
  device_array<Element>&                output,
  workspace& workspace) -> std::expected<void, error_t>
{
  std::optional<fiat::scan_method> effective_scan {};
  if constexpr (fiat::supports_chained_scan(Stage::skeleton))
  {
    const bool in_place =
      computation.source().buffer().buffer() == output.buffer().buffer();
    const auto resolved = resolve_scan_selection(
      context.device().selected_capabilities(),
      Stage::schedule.scan,
      in_place,
      Stage::schedule.items_per_invocation,
      sizeof(Element));
    if (!resolved) { return std::unexpected {resolved.error()}; }
    effective_scan = *resolved;
  }
  return bind_workspace<Stage>(workspace, effective_scan)
    .and_then(
      [ & ](const region_addresses<Stage>& regions)
        -> std::expected<void, error_t> {
        if constexpr (
          fiat::supports_chained_scan(Stage::skeleton) &&
          sizeof(Element) == sizeof(std::uint32_t))
        {
          if (*effective_scan == fiat::scan_method::chained_scan)
          {
            clear_chained_workspace<Stage>(
              command_buffer,
              context.group_size(),
              workspace,
              0UZ,
              computation.source().size());
          }
        }
        if constexpr (fiat::supports_chained_scan(Stage::skeleton))
        {
          if (*effective_scan != fiat::scan_method::chained_scan)
          {
            clear_scratch_counter(command_buffer, workspace, 0UZ);
          }
        }

        return record_kernel<Element>(
          command_buffer,
          context,
          computation.stage(),
          regions,
          effective_scan,
          computation.source(),
          output);
      });
}

export
template<fiat::scalar Element, class Stage>
[[nodiscard]]
auto
run(
  context&                              context,
  const array_pipeline<Element, Stage>& computation,
  device_array<Element>&                output,
  workspace& workspace) -> std::expected<void, error_t>
{
  return submit_and_wait(
    context,
    [ & ](
      vk::raii::CommandBuffer& command_buffer) -> std::expected<void, error_t> {
      if (
        auto error =
          record(command_buffer, context, computation, output, workspace);
        !error)
      {
        return error;
      }
      record_barrier(command_buffer, compute_write_to_any_read);
      return {};
    });
}

export
template<fiat::scalar Element, class Stage>
[[nodiscard]]
auto
run(
  context&                              context,
  const array_pipeline<Element, Stage>& computation,
  device_array<Element>&                output) -> std::expected<void, error_t>
{ return run(context, computation, output, context.default_workspace()); }

export
template<fiat::scalar Element, class Stage>
[[nodiscard]]
auto
run(context& context, const array_pipeline<Element, Stage>& computation)
  -> std::expected<device_array<Element>, error_t>
{ return run_into_new_array<Element>(context, computation); }

export struct execute_stage
{
  gpu::context& context;
};

export [[nodiscard]]
inline
auto
execute(context& context) -> execute_stage
{ return execute_stage {.context = context}; }

export struct keep_stage
{
  gpu::context& context;
};

export [[nodiscard]]
inline
auto
keep(context& context) -> keep_stage
{ return keep_stage {.context = context}; }

export
template<class Computation>
  requires requires(const Computation& computation) { computation.stage(); }
[[nodiscard]]
constexpr auto
workspace_requirements(const context&, const Computation& computation)
  -> workspace_sizes
{
  return fiat::workspace_of<std::remove_cvref_t<decltype(computation.stage())>>;
}

template<fiat::scalar Element, std::size_t Count>
[[nodiscard]]
auto
input_addresses(
  context& context,
  const std::array<std::reference_wrapper<const device_array<Element>>, Count>&
    inputs) -> std::expected<std::array<std::uint64_t, Count>, error_t>
{
  const std::uint32_t count = inputs.front().get().size();
  if (
    !std::ranges::all_of(
      inputs,
      std::bind_front(std::equal_to {}, count),
      &device_array<Element>::size))
  {
    return std::unexpected {make_app_error(app_error_code::invalid_data_size)};
  }

  std::array<std::uint64_t, Count> addresses {};
  for (auto&& [ input, address ] : std::views::zip(inputs, addresses))
  {
    const auto view = input.get().addressed_view(context.device());
    if (!view) { return std::unexpected {view.error()}; }
    address = view->device_address();
  }
  return addresses;
}

export
template<fiat::scalar Element, class Stage>
  requires (fiat::is_reduce_skeleton(Stage::skeleton))
[[nodiscard]]
auto
record(
  vk::raii::CommandBuffer&             command_buffer,
  context&                             context,
  const sink_pipeline<Element, Stage>& computation,
  workspace& workspace) -> std::expected<void, error_t>
{
  const auto regions = bind_workspace<Stage>(workspace);
  if (!regions) { return std::unexpected {regions.error()}; }

  clear_scratch_counter(command_buffer, workspace, 0UZ);
  const auto inputs = input_addresses(context, computation.inputs());
  if (!inputs) { return std::unexpected {inputs.error()}; }

  port_addresses<Element, Stage> addresses {};
  std::ranges::copy(*inputs, addresses.begin());
  addresses[ input_count_of<Stage> ] =
    workspace.address(workspace_region::scratch) +
    fiat::partial_result_offset<Element>;
  std::ranges::copy(
    *regions, std::span {addresses}.last(regions->size()).begin());

  return record_kernel<Element>(
    command_buffer,
    context,
    computation.stage(),
    addresses,
    computation.source().size());
}

template<fiat::scalar Element, class Stage>
[[nodiscard]]
auto
record_sink_result(
  vk::raii::CommandBuffer&             command_buffer,
  context&                             context,
  const sink_pipeline<Element, Stage>& computation,
  workspace&                           workspace,
  vk::Buffer                           destination,
  const vk::MemoryBarrier2&            after) -> std::expected<void, error_t>
{
  return record(command_buffer, context, computation, workspace)
    .transform([ & ] -> void {
      record_result_copy<Element>(
        command_buffer,
        workspace.buffer().buffer(),
        workspace.offset(workspace_region::scratch) +
          fiat::partial_result_offset<Element>,
        destination,
        after);
    });
}

export
template<fiat::scalar Element, class Stage>
  requires (fiat::is_reduce_skeleton(Stage::skeleton))
[[nodiscard]]
auto
run(
  context&                             context,
  const sink_pipeline<Element, Stage>& computation,
  workspace& workspace) -> std::expected<Element, error_t>
{
  return submit_and_wait(
    context,
    [ & ](
      vk::raii::CommandBuffer& command_buffer) -> std::expected<void, error_t> {
      return record_sink_result(
        command_buffer,
        context,
        computation,
        workspace,
        context.reduce_readback().buffer(),
        copy_write_to_host_read);
    })
    .and_then([ & ] -> std::expected<Element, error_t> {
      return read_scalar<Element>(context);
    });
}

export
template<fiat::scalar Element, class Stage>
  requires (fiat::is_reduce_skeleton(Stage::skeleton))
[[nodiscard]]
auto
run(context& context, const sink_pipeline<Element, Stage>& computation)
  -> std::expected<Element, error_t>
{ return run(context, computation, context.default_workspace()); }

export
template<fiat::scalar Element, class Stage>
  requires (fiat::is_reduce_skeleton(Stage::skeleton))
[[nodiscard]]
auto
operator |(const sink_pipeline<Element, Stage>& computation, keep_stage stage)
  -> std::expected<device_scalar<Element>, error_t>
{
  auto& context = stage.context;
  auto  slot    = allocate_scalar<Element>(context);
  if (!slot) { return std::unexpected {slot.error()}; }

  return submit_and_wait(
    context,
    [ & ](
      vk::raii::CommandBuffer& command_buffer) -> std::expected<void, error_t> {
      const auto regions = bind_workspace<Stage>(context.default_workspace());
      if (!regions) { return std::unexpected {regions.error()}; }

      clear_scratch_counter(command_buffer, context.default_workspace(), 0UZ);
      const auto inputs = input_addresses(context, computation.inputs());
      if (!inputs) { return std::unexpected {inputs.error()}; }

      port_addresses<Element, Stage> addresses {};
      std::ranges::copy(*inputs, addresses.begin());
      addresses[ input_count_of<Stage> ] = slot->address();
      std::ranges::copy(
        *regions, std::span {addresses}.last(regions->size()).begin());

      if (
        auto error = record_kernel<Element>(
          command_buffer,
          context,
          computation.stage(),
          addresses,
          computation.source().size());
        !error)
      {
        return error;
      }
      record_barrier(command_buffer, compute_write_to_any_read);
      return {};
    })
    .transform([ & ] -> device_scalar<Element> { return std::move(*slot); });
}

template<fiat::scalar Element, class Stage>
inline constexpr std::uint32_t result_port_size {
  stage_ports<Element, Stage>::sizes.back(),
};

template<fiat::scalar Element, class Stage>
using result_port_element = std::tuple_element_t<
  std::tuple_size_v<typename stage_ports<Element, Stage>::elements> - 1UZ,
  typename stage_ports<Element, Stage>::elements
>;

export
template<fiat::scalar Element, class Stage>
  requires (
    result_port_size<Element, Stage> != 0U &&
    !fiat::is_reduce_skeleton(Stage::skeleton))
[[nodiscard]]
auto
record(
  vk::raii::CommandBuffer&                           command_buffer,
  context&                                           context,
  const sink_pipeline<Element, Stage>&               computation,
  device_array<result_port_element<Element, Stage>>& result)
  -> std::expected<void, error_t>
{
  const std::array    sizes {computation.source().size(), result.size()};
  const std::uint32_t count = sizes.front();
  if (
    !std::ranges::equal(
      sizes,
      stage_ports<Element, Stage>::sizes,
      [ & ](std::uint32_t size, std::uint32_t required) -> bool {
        return size == (required == 0U ? count : required);
      }))
  {
    return std::unexpected {make_app_error(app_error_code::invalid_data_size)};
  }

  record_barrier(command_buffer, compute_to_transfer_write);
  command_buffer.fillBuffer(
    result.buffer().buffer(), 0UZ, result.size_bytes(), 0U);
  record_barrier(command_buffer, transfer_write_to_compute);
  return record_kernel<Element>(
    command_buffer,
    context,
    computation.stage(),
    {},
    computation.source(),
    result);
}

export
template<fiat::scalar Element, class Stage>
  requires (
    result_port_size<Element, Stage> != 0U &&
    !fiat::is_reduce_skeleton(Stage::skeleton))
[[nodiscard]]
auto
run(
  context&                                           context,
  const sink_pipeline<Element, Stage>&               computation,
  device_array<result_port_element<Element, Stage>>& result)
  -> std::expected<void, error_t>
{
  return submit_and_wait(
    context,
    [ & ](
      vk::raii::CommandBuffer& command_buffer) -> std::expected<void, error_t> {
      if (
        auto error = record(command_buffer, context, computation, result);
        !error)
      {
        return error;
      }
      record_barrier(command_buffer, compute_write_to_any_read);
      return {};
    });
}

export
template<fiat::scalar Element, class Stage>
  requires (
    result_port_size<Element, Stage> != 0U &&
    !fiat::is_reduce_skeleton(Stage::skeleton))
[[nodiscard]]
auto
run(context& context, const sink_pipeline<Element, Stage>& computation)
  -> std::expected<device_array<result_port_element<Element, Stage>>, error_t>
{
  using result_element = result_port_element<Element, Stage>;
  return context.allocate<result_element>(result_port_size<Element, Stage>)
    .and_then(
      [ & ](device_array<result_element>&& result)
        -> std::expected<device_array<result_element>, error_t> {
        return run(context, computation, result)
          .transform([ & ] -> device_array<result_element> {
            return std::move(result);
          });
      });
}

export template<fiat::scalar Element>
struct compacted
{
  device_array<Element>       values;
  device_array<std::uint32_t> count;
};

export template<class CompactStage>
struct select_stage
{
  CompactStage stage;
};

export
template<
  std::uint32_t Items = fiat::default_items_per_invocation,
  class Predicate,
  class... Arguments
>
[[nodiscard]]
constexpr auto
select(Predicate predicate, Arguments... arguments)
  -> select_stage<decltype(fiat::compact<Items>(predicate, arguments...))>
{ return {fiat::compact<Items>(predicate, arguments...)}; }

export
template<class CompactStage, fiat::collective_path Path>
  requires requires(CompactStage stage, Path path) { stage | path; }
[[nodiscard]]
constexpr auto
operator |(select_stage<CompactStage> selected, Path path)
{
  return select_stage<decltype(selected.stage | path)> {selected.stage | path};
}

export
template<class CompactStage, fiat::compact_method Method>
  requires requires(
    CompactStage stage, fiat::forced_compact_method_t<Method> tag) {
    stage | tag;
  }
[[nodiscard]]
constexpr auto
operator |(
  select_stage<CompactStage>            selected,
  fiat::forced_compact_method_t<Method> method)
{
  return select_stage<decltype(selected.stage | method)> {
    selected.stage | method
  };
}

export template<fiat::scalar Element, class CompactStage>
class select_pipeline
{
public:
  explicit select_pipeline(
    const device_array<Element>& source, CompactStage stage)
  : source_ {source}, stage_ {std::move(stage)}
  {}

  [[nodiscard]]
  auto
  source() const noexcept -> const device_array<Element>&
  { return source_; }

  [[nodiscard]]
  auto
  stage() const noexcept -> const CompactStage&
  { return stage_; }

private:
  const device_array<Element>& source_;
  CompactStage                 stage_;
};

export
template<fiat::scalar Element, class CompactStage>
[[nodiscard]]
auto
operator |(
  const device_array<Element>& source, select_stage<CompactStage> selected)
{
  if constexpr (!fiat::archetype_stage<CompactStage, Element>)
  {
    static_assert(false, select_mismatch);
  }
  else
  {
    return select_pipeline<Element, CompactStage> {
      source, std::move(selected.stage)
    };
  }
}

export
template<fiat::scalar Element, class CompactStage, fiat::collective_path Path>
  requires requires(CompactStage stage, Path path) { stage | path; }
[[nodiscard]]
auto
operator |(const select_pipeline<Element, CompactStage>& current, Path path)
{
  return current.source() |
         (select_stage<CompactStage> {current.stage()} | path);
}

export
template<fiat::scalar Element, class CompactStage, fiat::compact_method Method>
  requires requires(
    CompactStage stage, fiat::forced_compact_method_t<Method> tag) {
    stage | tag;
  }
[[nodiscard]]
auto
operator |(
  const select_pipeline<Element, CompactStage>& current,
  fiat::forced_compact_method_t<Method>         method)
{
  return current.source() |
         (select_stage<CompactStage> {current.stage()} | method);
}

export
template<fiat::scalar Element, class CompactStage>
[[nodiscard]]
auto
record_select_fused(
  vk::raii::CommandBuffer&                      command_buffer,
  context&                                      context,
  const select_pipeline<Element, CompactStage>& computation,
  compacted<Element>&                           result,
  workspace& workspace) -> std::expected<void, error_t>
{
  const auto regions = bind_workspace<CompactStage>(workspace);
  if (!regions) { return std::unexpected {regions.error()}; }

  clear_chained_workspace<CompactStage>(
    command_buffer,
    context.group_size(),
    workspace,
    0UZ,
    computation.source().size());
  return record_kernel<Element>(
    command_buffer,
    context,
    computation.stage(),
    *regions,
    computation.source(),
    result.values,
    result.count);
}

export
template<fiat::scalar Element, class CompactStage>
[[nodiscard]]
auto
record_select_fallback(
  vk::raii::CommandBuffer&                      command_buffer,
  context&                                      context,
  const select_pipeline<Element, CompactStage>& computation,
  device_array<std::uint32_t>&                  flags,
  device_array<std::uint32_t>&                  indices,
  compacted<Element>&                           result,
  workspace& workspace) -> std::expected<void, error_t>
{
  const fiat::predicate_stage<typename CompactStage::predicate_type>
    predicate_stage {.arguments = computation.stage().arguments};
  record_barrier(command_buffer, compute_reuse);
  if (
    auto error = record_kernel<Element>(
      command_buffer, context, predicate_stage, {}, computation.source(), flags);
    !error)
  {
    return error;
  }
  record_barrier(command_buffer, compute_reuse);
  if constexpr (CompactStage::schedule.collective.has_value())
  {
    if (
      auto error = record(
        command_buffer,
        context,
        flags |
          fiat::exclusive_scan(fiat::plus {}, 0U) |
          fiat::forced_path<*CompactStage::schedule.collective>,
        indices,
        workspace);
      !error)
    {
      return std::unexpected {error.error()};
    }
  }
  else
  {
    if (
      auto error = record(
        command_buffer,
        context,
        flags | fiat::exclusive_scan(fiat::plus {}, 0U),
        indices,
        workspace);
      !error)
    {
      return std::unexpected {error.error()};
    }
  }
  record_barrier(command_buffer, compute_write_to_any_read);
  return record_kernel<Element>(
    command_buffer,
    context,
    fiat::scatter(),
    {},
    computation.source(),
    result.values,
    flags,
    indices,
    result.count);
}

export
template<fiat::scalar Element, class CompactStage>
[[nodiscard]]
auto
record(
  vk::raii::CommandBuffer&                      command_buffer,
  context&                                      context,
  const select_pipeline<Element, CompactStage>& computation,
  device_array<std::uint32_t>&                  flags,
  device_array<std::uint32_t>&                  indices,
  compacted<Element>&                           result,
  workspace& workspace) -> std::expected<void, error_t>
{
  const bool in_place =
    computation.source().buffer().buffer() == result.values.buffer().buffer();
  const auto resolved = resolve_compact_selection(
    context.device().selected_capabilities(),
    CompactStage::schedule.compact,
    in_place,
    CompactStage::schedule.items_per_invocation);
  if (!resolved) { return std::unexpected {resolved.error()}; }

  if constexpr (
    CompactStage::schedule.compact != fiat::compact_method::fallback_chain)
  {
    if (*resolved == fiat::compact_method::fused_single_pass)
    {
      return record_select_fused(
        command_buffer, context, computation, result, workspace);
    }
  }

  if constexpr (
    CompactStage::schedule.compact != fiat::compact_method::fused_single_pass)
  {
    return record_select_fallback(
      command_buffer, context, computation, flags, indices, result, workspace);
  }

  return std::unexpected {
    make_app_error(app_error_code::unsupported_operation),
  };
}

export
template<fiat::scalar Element, class CompactStage>
[[nodiscard]]
auto
run(context& context, const select_pipeline<Element, CompactStage>& computation)
  -> std::expected<compacted<Element>, error_t>
{
  const auto count    = computation.source().size();
  const auto resolved = resolve_compact_selection(
    context.device().selected_capabilities(),
    CompactStage::schedule.compact,
    false,
    CompactStage::schedule.items_per_invocation);

  auto values = context.allocate<Element>(count);
  if (!values) { return std::unexpected {values.error()}; }
  auto kept_count = context.allocate<std::uint32_t>(1U);
  if (!kept_count) { return std::unexpected {kept_count.error()}; }

  compacted<Element> result {
    .values = std::move(*values),
    .count  = std::move(*kept_count),
  };

  if constexpr (
    CompactStage::schedule.compact != fiat::compact_method::fallback_chain)
  {
    if (*resolved == fiat::compact_method::fused_single_pass)
    {
      return submit_and_wait(
        context,
        [ & ](vk::raii::CommandBuffer& command_buffer)
          -> std::expected<void, error_t> {
          if (
            auto error = record_select_fused(
              command_buffer,
              context,
              computation,
              result,
              context.default_workspace());
            !error)
          {
            return error;
          }
          record_barrier(command_buffer, compute_write_to_any_read);
          return {};
        })
        .transform([ & ] -> compacted<Element> { return std::move(result); });
    }
  }

  if constexpr (
    CompactStage::schedule.compact != fiat::compact_method::fused_single_pass)
  {
    auto flags = context.allocate<std::uint32_t>(count);
    if (!flags) { return std::unexpected {flags.error()}; }
    auto indices = context.allocate<std::uint32_t>(count);
    if (!indices) { return std::unexpected {indices.error()}; }

    return submit_and_wait(
      context,
      [ & ](vk::raii::CommandBuffer& command_buffer)
        -> std::expected<void, error_t> {
        if (
          auto error = record_select_fallback(
            command_buffer,
            context,
            computation,
            *flags,
            *indices,
            result,
            context.default_workspace());
          !error)
        {
          return error;
        }
        record_barrier(command_buffer, compute_write_to_any_read);
        return {};
      })
      .transform([ & ] -> compacted<Element> { return std::move(result); });
  }

  return std::unexpected {
    make_app_error(app_error_code::unsupported_operation),
  };
}

template<class Computation>
concept runnable = requires(context& context, const Computation& computation) {
  run(context, computation);
};

export
template<runnable Computation>
[[nodiscard]]
auto
operator |(const Computation& computation, execute_stage stage)
  -> decltype(auto)
{ return run(stage.context, computation); }

export template<fiat::unsigned_scalar Element>
struct partitioned
{
  device_array<Element>       keys;
  device_array<std::uint32_t> companions;
};

template<class Type>
concept forced_scan_tag =
  fiat::scan_method_path<Type> && !fiat::collective_path<Type>;

export template<
  std::uint32_t Buckets,
  class Key,
  fiat::collective_path auto  Path,
  fiat::scan_method_path auto ScanMethod,
  fiat::scalar auto... Arguments
>
struct stable_bucket_partition_call
{
  template<fiat::unsigned_scalar KeyElement>
  [[nodiscard]]
  auto
  operator ()(context& context, const device_array<KeyElement>& keys) const
    -> std::expected<device_array<KeyElement>, error_t>
  { return partition(context, keys); }

  template<fiat::unsigned_scalar KeyElement>
  [[nodiscard]]
  auto
  operator ()(
    context&                           context,
    const device_array<KeyElement>&    keys,
    const device_array<std::uint32_t>& companions) const
    -> std::expected<partitioned<KeyElement>, error_t>
  { return partition(context, keys, companions); }

private:
  template<fiat::unsigned_scalar KeyElement, fiat::scalar... Extra>
  [[nodiscard]]
  auto
  partition(
    context&                        context,
    const device_array<KeyElement>& keys,
    const device_array<Extra>&... extra) const
    -> std::expected<
      std::conditional_t<
        sizeof...(Extra) == 0UZ,
        device_array<KeyElement>,
        partitioned<KeyElement>
      >,
      error_t
    >
  {
    static_assert(
      sizeof...(Extra) <= 1UZ,
      "vkpp::gpu::stable_bucket_partition carries at most one companion");
    static_assert(
      (std::same_as<Extra, std::uint32_t> && ...),
      "vkpp::gpu::stable_bucket_partition companions are std::uint32_t");
    if (keys.size() == 0U)
    {
      return std::unexpected {make_app_error(app_error_code::invalid_count)};
    }

    constexpr auto source = [] -> auto {
      return fiat::stable_bucket_partition<
        KeyElement,
        Buckets,
        sizeof...(extra) == 0UZ ? 0U : 1U,
        decltype(Path),
        fiat::default_items_per_invocation,
        decltype(ScanMethod)
      >(Key {}, Arguments...);
    };
    using output_type = std::conditional_t<
      sizeof...(Extra) == 0UZ,
      device_array<KeyElement>,
      partitioned<KeyElement>
    >;

    auto keys_out = context.allocate<KeyElement>(keys.size());
    if (!keys_out) { return std::unexpected {keys_out.error()}; }

    if constexpr (sizeof...(Extra) == 0UZ)
    {
      const auto sizes =
        workspace_requirements(context, source, keys, *keys_out);
      auto workspace = context.allocate_workspace(sizes);
      if (!workspace) { return std::unexpected {workspace.error()}; }
      return run(context, source, *workspace, keys, *keys_out)
        .transform([ & ] -> output_type { return std::move(*keys_out); });
    }
    else
    {
      auto companions_out = context.allocate<std::uint32_t>(keys.size());
      if (!companions_out) { return std::unexpected {companions_out.error()}; }
      const auto& companion = std::get<0>(std::tie(extra...));
      const auto  sizes     = workspace_requirements(
        context, source, keys, companion, *keys_out, *companions_out);
      auto workspace = context.allocate_workspace(sizes);
      if (!workspace) { return std::unexpected {workspace.error()}; }
      return run(
        context, source, *workspace, keys, companion, *keys_out, *companions_out)
        .transform([ & ] -> output_type {
          return {
            .keys       = std::move(*keys_out),
            .companions = std::move(*companions_out),
          };
        });
    }
  }
};

template<std::uint32_t Buckets, class Key>
struct stable_bucket_partition_binder
{
  template<auto Path, auto ScanMethod, fiat::scalar auto... Arguments>
  static consteval
  auto
  make()
    -> stable_bucket_partition_call<Buckets, Key, Path, ScanMethod, Arguments...>
  { return {}; }

  template<auto... Tail>
  static consteval
  auto
  apply()
  {
    constexpr auto stored = std::tuple {Tail...};
    constexpr auto count  = sizeof...(Tail);
    if constexpr (count == 0UZ)
    {
      return make<fiat::device_chosen, fiat::device_chosen>();
    }
    else
    {
      constexpr auto last = std::get<count - 1UZ>(stored);
      using last_type     = std::remove_cvref_t<decltype(last)>;
      if constexpr (forced_scan_tag<last_type>)
      {
        if constexpr (count == 1UZ)
        {
          return make<fiat::device_chosen, last>();
        }
        else
        {
          constexpr auto previous = std::get<count - 2UZ>(stored);
          using previous_type     = std::remove_cvref_t<decltype(previous)>;
          if constexpr (fiat::collective_path<previous_type>)
          {
            return
              [ & ]<std::size_t... Indexes>(std::index_sequence<Indexes...>) {
                return make<previous, last, std::get<Indexes>(stored)...>();
              }(std::make_index_sequence<count - 2UZ> {});
          }
          else
          {
            return
              [ & ]<std::size_t... Indexes>(std::index_sequence<Indexes...>) {
                return make<
                  fiat::device_chosen,
                  last,
                  std::get<Indexes>(stored)...
                >();
              }(std::make_index_sequence<count - 1UZ> {});
          }
        }
      }
      else if constexpr (fiat::collective_path<last_type>)
      {
        return [ & ]<std::size_t... Indexes>(std::index_sequence<Indexes...>) {
          return make<last, fiat::device_chosen, std::get<Indexes>(stored)...>();
        }(std::make_index_sequence<count - 1UZ> {});
      }
      else
      {
        return [ & ]<std::size_t... Indexes>(std::index_sequence<Indexes...>) {
          return make<
            fiat::device_chosen,
            fiat::device_chosen,
            std::get<Indexes>(stored)...
          >();
        }(std::make_index_sequence<count> {});
      }
    }
  }
};

export
template<std::uint32_t Buckets, class Key, auto... Tail>
[[nodiscard]]
consteval auto
stable_bucket_partition()
{
  return stable_bucket_partition_binder<Buckets, Key>::template apply<Tail...>();
}

export
template<class Key, auto Shift, auto... Tail>
  requires requires { Key::bits; }
[[nodiscard]]
consteval auto
stable_bucket_partition()
{
  return stable_bucket_partition_binder<(1U << Key::bits), Key>::template apply<
    Shift,
    Tail...
  >();
}

template<fiat::scalar Element>
void
record_array_copy(
  vk::raii::CommandBuffer&     command_buffer,
  const device_array<Element>& source,
  device_array<Element>&       destination)
{
  const vk::BufferCopy region {.size = destination.size_bytes()};
  command_buffer.copyBuffer(
    source.buffer().buffer(), destination.buffer().buffer(), region);
}

export template<
  fiat::collective_path auto  Path,
  fiat::scan_method_path auto ScanMethod,
  std::uint32_t               DigitBits = 8U
>
struct radix_sort_call
{
  template<fiat::unsigned_scalar KeyElement>
  [[nodiscard]]
  auto
  operator ()(context& context, const device_array<KeyElement>& keys) const
    -> std::expected<device_array<KeyElement>, error_t>
  { return sort(context, keys); }

  template<fiat::unsigned_scalar KeyElement>
  [[nodiscard]]
  auto
  operator ()(
    context&                           context,
    const device_array<KeyElement>&    keys,
    const device_array<std::uint32_t>& companions) const
    -> std::expected<partitioned<KeyElement>, error_t>
  { return sort(context, keys, companions); }

private:
  template<fiat::unsigned_scalar KeyElement, fiat::scalar... Extra>
  [[nodiscard]]
  auto
  sort(
    context&                        context,
    const device_array<KeyElement>& keys,
    const device_array<Extra>&... extra) const
    -> std::expected<
      std::conditional_t<
        sizeof...(Extra) == 0UZ,
        device_array<KeyElement>,
        partitioned<KeyElement>
      >,
      error_t
    >
  {
    static_assert(
      sizeof...(Extra) <= 1UZ,
      "vkpp::gpu::radix_sort carries at most one companion");
    static_assert(
      (std::same_as<Extra, std::uint32_t> && ...),
      "vkpp::gpu::radix_sort companions are std::uint32_t");

    if (keys.size() == 0)
    {
      return std::unexpected {make_app_error(app_error_code::invalid_count)};
    }
    if (((extra.size() != keys.size()) || ...))
    {
      return std::unexpected {
        make_app_error(app_error_code::invalid_data_size),
      };
    }

    constexpr auto source = [] -> auto {
      return fiat::radix_sort<
        KeyElement,
        DigitBits,
        sizeof...(Extra) == 0UZ ? 0U : 1U,
        decltype(Path),
        fiat::default_items_per_invocation,
        decltype(ScanMethod)
      >();
    };
    using output_type = std::conditional_t<
      sizeof...(Extra) == 0UZ,
      device_array<KeyElement>,
      partitioned<KeyElement>
    >;

    auto keys_out = context.allocate<KeyElement>(keys.size());
    if (!keys_out) { return std::unexpected {keys_out.error()}; }

    if constexpr (sizeof...(Extra) == 0UZ)
    {
      const auto sizes     = workspace_requirements(context, source, *keys_out);
      auto       workspace = context.allocate_workspace(sizes);
      if (!workspace) { return std::unexpected {workspace.error()}; }
      return submit_and_wait(
        context,
        [ & ](vk::raii::CommandBuffer& command_buffer)
          -> std::expected<void, error_t> {
          record_array_copy(command_buffer, keys, *keys_out);
          record_barrier(command_buffer, copy_write_to_compute);
          if (
            auto error =
              record(command_buffer, context, source, *workspace, *keys_out);
            !error)
          {
            return error;
          }
          record_barrier(command_buffer, compute_write_to_any_read);
          return {};
        })
        .transform([ & ] -> output_type { return std::move(*keys_out); });
    }
    else
    {
      auto companions_out = context.allocate<std::uint32_t>(keys.size());
      if (!companions_out) { return std::unexpected {companions_out.error()}; }
      const auto& companion = std::get<0>(std::tie(extra...));
      const auto  sizes =
        workspace_requirements(context, source, *keys_out, *companions_out);
      auto workspace = context.allocate_workspace(sizes);
      if (!workspace) { return std::unexpected {workspace.error()}; }
      return submit_and_wait(
        context,
        [ & ](vk::raii::CommandBuffer& command_buffer)
          -> std::expected<void, error_t> {
          record_array_copy(command_buffer, keys, *keys_out);
          record_array_copy(command_buffer, companion, *companions_out);
          record_barrier(command_buffer, copy_write_to_compute);
          if (
            auto error = record(
              command_buffer,
              context,
              source,
              *workspace,
              *keys_out,
              *companions_out);
            !error)
          {
            return error;
          }
          record_barrier(command_buffer, compute_write_to_any_read);
          return {};
        })
        .transform([ & ] -> output_type {
          return {
            std::move(*keys_out),
            std::move(*companions_out),
          };
        });
    }
  }
};

struct radix_sort_t
{
  template<fiat::unsigned_scalar KeyElement, class... Rest>
  [[nodiscard]]
  auto
  operator ()(
    context& context, const device_array<KeyElement>& keys, const Rest&... rest)
    const
  {
    constexpr std::size_t companion_count {
      [] consteval -> std::size_t {
        std::size_t count {};
        (
          [ & ] {
            if constexpr (
              std::same_as<
                std::remove_cvref_t<Rest>,
                device_array<std::uint32_t>
              >)
            {
              ++count;
            }
          }(),
          ...);
        return count;
      }(),
    };
    static_assert(
      companion_count <= 1UZ,
      "vkpp::gpu::radix_sort carries at most one companion");

    using rest_types = std::tuple<std::remove_cvref_t<Rest>...>;
    constexpr bool companion_first {
      [] consteval -> bool {
        if constexpr (sizeof...(Rest) == 0UZ) { return false; }
        else
        {
          return std::same_as<
            std::tuple_element_t<0UZ, rest_types>,
            device_array<std::uint32_t>
          >;
        }
      }(),
    };
    static_assert(
      companion_count == 0UZ || companion_first,
      "vkpp::gpu::radix_sort takes the companion array before its tags");

    constexpr std::uint32_t digit_tags {
      (0U + ... + (fiat::digit_width_tag<std::remove_cvref_t<Rest>> ? 1U : 0U)),
    };
    constexpr std::uint32_t path_tags {
      (0U +
        ... +
        (fiat::collective_path<std::remove_cvref_t<Rest>> &&
              !fiat::scan_method_path<std::remove_cvref_t<Rest>>
            ? 1U
            : 0U)),
    };
    constexpr std::uint32_t scan_tags {
      (0U +
        ... +
        (fiat::scan_method_path<std::remove_cvref_t<Rest>> &&
              !fiat::collective_path<std::remove_cvref_t<Rest>>
            ? 1U
            : 0U)),
    };
    constexpr std::uint32_t default_tags {
      (0U +
        ... +
        (std::same_as<std::remove_cvref_t<Rest>, fiat::device_chosen_t>
            ? 1U
            : 0U)),
    };
    static_assert(
      digit_tags <= 1U, "vkpp::gpu::radix_sort takes at most one fiat::digit");
    static_assert(
      path_tags <= 1U,
      "vkpp::gpu::radix_sort takes at most one collective path");
    static_assert(
      scan_tags <= 1U, "vkpp::gpu::radix_sort takes at most one scan method");
    static_assert(
      default_tags <= 1U,
      "vkpp::gpu::radix_sort takes at most one fiat::device_chosen tag");
    static_assert(
      digit_tags +
          path_tags +
          scan_tags +
          default_tags +
          static_cast<std::uint32_t>(companion_count) ==
        sizeof...(Rest),
      "vkpp::gpu::radix_sort trailing arguments are one companion array and "
      "tags: a fiat::digit, a collective path or a scan method");

    constexpr std::uint32_t digit_bits {
      [] consteval -> std::uint32_t {
        std::uint32_t value {8U};
        (
          [ & ] {
            if constexpr (fiat::digit_width_tag<std::remove_cvref_t<Rest>>)
            {
              value = std::remove_cvref_t<Rest>::bits;
            }
          }(),
          ...);
        return value;
      }(),
    };

    using path_type = decltype([ & ] consteval {
      if constexpr (path_tags == 0U) { return fiat::device_chosen; }
      else
      {
        return std::get<0UZ>(std::tuple_cat([ & ] {
          if constexpr (
            fiat::collective_path<std::remove_cvref_t<Rest>> &&
            !fiat::scan_method_path<std::remove_cvref_t<Rest>>)
          {
            return std::tuple {rest};
          }
          else
          {
            return std::tuple {};
          }
        }()...));
      }
    }());
    using scan_type = decltype([ & ] consteval {
      if constexpr (scan_tags == 0U) { return fiat::device_chosen; }
      else
      {
        return std::get<0UZ>(std::tuple_cat([ & ] {
          if constexpr (
            fiat::scan_method_path<std::remove_cvref_t<Rest>> &&
            !fiat::collective_path<std::remove_cvref_t<Rest>>)
          {
            return std::tuple {rest};
          }
          else
          {
            return std::tuple {};
          }
        }()...));
      }
    }());

    constexpr auto call =
      radix_sort_call<path_type {}, scan_type {}, digit_bits> {};

    if constexpr (companion_count == 0UZ) { return call(context, keys); }
    else
    {
      return call(context, keys, std::get<0UZ>(std::tie(rest...)));
    }
  }
};

export inline constexpr radix_sort_t radix_sort {};

} // namespace vkpp::gpu
