export module vkpp.gpu:workspace;

import std;
import vulkan;
import fiat;

import vkpp.error;
import vkpp.device;
import vkpp.buffer;

namespace vkpp::gpu
{

export class context;

export using workspace_sizes = fiat::workspace_sizes;

export enum class workspace_region : std::uint8_t
{
  table,
  ping_pong,
  scratch,
  chained,
};

inline constexpr std::array workspace_regions {
  workspace_region::table,
  workspace_region::ping_pong,
  workspace_region::scratch,
  workspace_region::chained,
};

inline constexpr vk::DeviceSize region_alignment {16U};

export struct zero_initialized_t
{
  explicit zero_initialized_t() = default;
};

export inline constexpr zero_initialized_t zero_initialized {};

export struct not_zero_initialized_t
{
  explicit not_zero_initialized_t() = default;
};

export inline constexpr not_zero_initialized_t not_zero_initialized {};

inline constexpr workspace_sizes default_workspace_sizes {
  .scratch_bytes = fiat::detail::partial_scratch_bytes_for<std::uint64_t>,
  .chained_bytes =
    fiat::detail::chained_scratch_bytes<fiat::default_items_per_invocation>,
};

[[nodiscard]]
constexpr
auto
aligned_region_bytes(std::size_t bytes) -> vk::DeviceSize
{
  const auto padded =
    std::saturating_add(vk::DeviceSize {bytes}, region_alignment - 1U);
  return padded - padded % region_alignment;
}

[[nodiscard]]
constexpr
auto
region_bounds(const workspace_sizes& sizes) -> std::array<vk::DeviceSize, 5UZ>
{
  const auto                      regions = sizes.regions();
  std::array<vk::DeviceSize, 5UZ> bounds {};
  for (const auto index : std::views::indices(regions.size()))
  {
    bounds[ index + 1UZ ] = std::saturating_add(
      bounds[ index ], aligned_region_bytes(regions[ index ]));
  }
  return bounds;
}

[[nodiscard]]
constexpr
auto
workspace_bytes(const workspace_sizes& sizes) -> vk::DeviceSize
{ return region_bounds(sizes).back(); }

[[nodiscard]]
constexpr
auto
covers(const workspace_sizes& available, const workspace_sizes& required)
  -> bool
{
  return std::ranges::equal(
    available.regions(), required.regions(), std::ranges::greater_equal {});
}

export class workspace
{
public:
  [[nodiscard]]
  auto
  sizes() const noexcept -> const workspace_sizes&
  { return sizes_; }

  [[nodiscard]]
  auto
  buffer() const noexcept -> const device_address_buffer&
  { return buffer_; }

  [[nodiscard]]
  auto
  offset(workspace_region region) const noexcept -> vk::DeviceSize
  { return region_bounds(sizes_)[ std::to_underlying(region) ]; }

  [[nodiscard]]
  auto
  address(workspace_region region) const noexcept -> vk::DeviceAddress
  { return base_address_ + offset(region); }

private:
  friend class context;

  workspace(
    device_address_buffer&& buffer,
    const workspace_sizes&  sizes,
    vk::DeviceAddress       base_address)
  : buffer_ {std::move(buffer)}, sizes_(sizes), base_address_(base_address)
  {}

  device_address_buffer buffer_;
  workspace_sizes       sizes_;
  vk::DeviceAddress     base_address_ {};
};

template<class Stage>
using region_addresses =
  std::array<vk::DeviceAddress, fiat::workspace_port_count<Stage>>;

template<class Stage>
[[nodiscard]]
auto
bind_workspace(
  const workspace&                 available,
  std::optional<fiat::scan_method> selected_scan = std::nullopt)
  -> std::expected<region_addresses<Stage>, error_t>
{
  constexpr auto required = fiat::workspace_of<Stage>;
  if constexpr (Stage::skeleton == fiat::skeleton_kind::compact)
  {
    if (available.sizes().chained_bytes < required.chained_bytes)
    {
      return std::unexpected {
        make_app_error(app_error_code::invalid_data_size),
      };
    }
    return region_addresses<Stage> {
      available.address(workspace_region::chained),
    };
  }
  if constexpr (fiat::supports_chained_scan(Stage::skeleton))
  {
    const fiat::scan_method method =
      selected_scan.value_or(fiat::scan_method::reduce_then_scan);
    if (method == fiat::scan_method::chained_scan)
    {
      if (available.sizes().chained_bytes < required.chained_bytes)
      {
        return std::unexpected {
          make_app_error(app_error_code::invalid_data_size),
        };
      }
      return region_addresses<Stage> {
        available.address(workspace_region::chained),
      };
    }
    if (available.sizes().scratch_bytes < required.scratch_bytes)
    {
      return std::unexpected {
        make_app_error(app_error_code::invalid_data_size),
      };
    }
    return region_addresses<Stage> {
      available.address(workspace_region::scratch),
    };
  }
  if (!covers(available.sizes(), required))
  {
    return std::unexpected {make_app_error(app_error_code::invalid_data_size)};
  }
  region_addresses<Stage> addresses {};
  auto                    next = addresses.begin();
  for (const auto region : workspace_regions)
  {
    if (required.regions()[ std::to_underlying(region) ] != 0UZ)
    {
      *next++ = available.address(region);
    }
  }
  return addresses;
}

[[nodiscard]]
constexpr
auto
to_workspace_region(fiat::graph_buffer_region region) -> workspace_region
{
  return workspace_region {
    static_cast<std::underlying_type_t<workspace_region>>(
      std::to_underlying(region) - 1U),
  };
}

template<class Stage, std::size_t PortCount>
struct graph_node_addresses
{
  std::array<vk::DeviceAddress, PortCount> ports {};
  region_addresses<Stage>                  regions {};
};

template<
  std::size_t NodeIndex,
  std::size_t FirstPort,
  class Node,
  std::size_t NodeCount,
  std::size_t PortCount
>
[[nodiscard]]
auto
resolve_graph_node_addresses(
  const workspace&                                  available,
  const Node&                                       node,
  const fiat::graph_analysis<NodeCount, PortCount>& analysis,
  const std::array<vk::DeviceSize, PortCount>&      port_offsets,
  std::optional<fiat::scan_method> selected_scan = std::nullopt)
  -> graph_node_addresses<typename Node::stage_type, Node::port_count>
{
  graph_node_addresses<typename Node::stage_type, Node::port_count> result {};
  for (const auto port_index : std::views::indices(Node::port_count))
  {
    const auto& port = node.bound_ports[ port_index ];
    if (
      port.region != fiat::graph_buffer_region::external &&
      port.region != fiat::graph_buffer_region::unbound)
    {
      result.ports[ port_index ] =
        available.address(to_workspace_region(port.region)) +
        port_offsets[ FirstPort + port_index ];
    }
  }
  result.regions = node_region_addresses<typename Node::stage_type>(
    available, analysis.workspace_offsets[ NodeIndex ], selected_scan);
  return result;
}

template<class Stage>
[[nodiscard]]
auto
node_region_addresses(
  const workspace&                     available,
  const fiat::graph_workspace_offsets& offsets,
  std::optional<fiat::scan_method>     selected_scan = std::nullopt)
  -> region_addresses<Stage>
{
  constexpr auto   required = fiat::workspace_of<Stage>;
  const std::array region_offsets {
    offsets.table,
    offsets.ping_pong,
    offsets.scratch,
    offsets.chained,
  };
  if constexpr (Stage::skeleton == fiat::skeleton_kind::compact)
  {
    const auto index = std::to_underlying(workspace_region::chained);
    return {
      available.address(workspace_region::chained) +
        vk::DeviceSize {region_offsets[ index ]},
    };
  }
  if constexpr (fiat::supports_chained_scan(Stage::skeleton))
  {
    const fiat::scan_method method =
      selected_scan.value_or(fiat::scan_method::reduce_then_scan);
    const workspace_region region =
      method == fiat::scan_method::chained_scan
        ? workspace_region::chained
        : workspace_region::scratch;
    const auto index = std::to_underlying(region);
    return {
      available.address(region) + vk::DeviceSize {region_offsets[ index ]},
    };
  }
  region_addresses<Stage> addresses {};
  auto                    next = addresses.begin();
  for (const auto region : workspace_regions)
  {
    const auto index = std::to_underlying(region);
    if (required.regions()[ index ] != 0UZ)
    {
      *next++ =
        available.address(region) + vk::DeviceSize {region_offsets[ index ]};
    }
  }
  return addresses;
}

static_assert(workspace_bytes({.scratch_bytes = 4'104UZ}) == 4'112U);
static_assert(workspace_bytes(default_workspace_sizes) == 4'202'528U);
static_assert(
  region_bounds({.table_bytes = 1UZ, .scratch_bytes = 8UZ}) ==
  std::array<vk::DeviceSize, 5UZ> {0U, 16U, 16U, 32U, 32U});
static_assert(
  workspace_bytes({
    .table_bytes   = std::numeric_limits<std::size_t>::max(),
    .scratch_bytes = std::numeric_limits<std::size_t>::max(),
  }) == std::numeric_limits<vk::DeviceSize>::max());
static_assert(covers({.scratch_bytes = 4'104UZ}, {.scratch_bytes = 4'104UZ}));
static_assert(!covers({.scratch_bytes = 8UZ}, {.scratch_bytes = 4'104UZ}));

} // namespace vkpp::gpu
