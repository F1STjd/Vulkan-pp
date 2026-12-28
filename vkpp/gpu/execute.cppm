export module vkpp.gpu:execute;

import std;
import vulkan;
import fiat;

import vkpp.error;
import vkpp.integer;
import :recorder;
import :workspace;

namespace vkpp::gpu
{

export class context;

template<class Type>
inline constexpr bool is_fiat_graph {false};

template<class... Nodes>
inline constexpr bool is_fiat_graph<fiat::graph<Nodes...>> {true};

template<class GraphSource>
concept graph_source =
  std::is_empty_v<GraphSource> &&
  std::default_initializable<GraphSource> &&
  requires {
    { GraphSource {}() };
  } &&
  is_fiat_graph<std::remove_cvref_t<decltype(GraphSource {}())>>;

template<graph_source GraphSource>
inline constexpr auto graph_of = GraphSource {}();

template<class Node>
struct graph_node_traits;

template<class Stage, fiat::scalar Element>
struct graph_node_traits<fiat::graph_node<Stage, Element>>
{
  using stage_type   = Stage;
  using element_type = Element;
};

template<class... Nodes>
consteval
auto
flattened_ports(const std::tuple<Nodes...>& nodes)
  -> std::array<fiat::graph_port, (Nodes::port_count + ...)>
{
  std::array<fiat::graph_port, (Nodes::port_count + ...)> result {};
  std::size_t                                             offset {};
  std::apply(
    [ & ](const Nodes&... node) -> void {
      ((std::ranges::copy(node.bound_ports, result.begin() + offset),
         offset += Nodes::port_count),
        ...);
    },
    nodes);
  return result;
}

template<class... Nodes>
consteval
auto
node_first_ports() -> std::array<std::size_t, sizeof...(Nodes)>
{
  std::array<std::size_t, sizeof...(Nodes)> result {};
  std::size_t                               node_index {};
  std::size_t                               port_offset {};
  ((result[ node_index++ ] = port_offset, port_offset += Nodes::port_count),
    ...);
  return result;
}

consteval
auto
has_contract(const auto& graph) -> bool
{
  bool found {false};
  std::apply(
    [ & ](const auto&... node) -> void {
      ((found =
           found ||
           graph_node_traits<
             std::remove_cvref_t<decltype(node)>
           >::stage_type::skeleton == fiat::skeleton_kind::contract),
        ...);
    },
    graph.nodes);
  return found;
}

consteval
auto
has_ping_pong(const auto& graph) -> bool
{
  if (graph.analysis.final_allocation.has_value()) { return true; }
  bool found {false};
  std::apply(
    [ & ](const auto&... node) -> void {
      ((found =
           found ||
           std::ranges::any_of(
             node.bound_ports,
             [](const fiat::graph_port& port) -> bool {
               return port.region == fiat::graph_buffer_region::ping_pong;
             })),
        ...);
    },
    graph.nodes);
  return found;
}

template<std::size_t PortCount>
consteval
auto
external_allocation_count(const std::array<fiat::graph_port, PortCount>& ports)
  -> std::size_t
{
  std::array<std::size_t, PortCount> identities {};
  std::size_t                        count {};
  for (const auto& port : ports)
  {
    if (port.region == fiat::graph_buffer_region::external)
    {
      identities[ count++ ] = port.allocation_identity;
    }
  }
  std::ranges::sort(std::span {identities}.first(count));
  const auto duplicates =
    std::ranges::unique(std::span {identities}.first(count));
  return count - duplicates.size();
}

template<std::size_t ExternalCount, std::size_t PortCount>
consteval
auto
external_allocation_ids(const std::array<fiat::graph_port, PortCount>& ports)
  -> std::array<std::size_t, ExternalCount>
{
  std::array<std::size_t, PortCount> identities {};
  std::size_t                        count {};
  for (const auto& port : ports)
  {
    if (port.region == fiat::graph_buffer_region::external)
    {
      identities[ count++ ] = port.allocation_identity;
    }
  }
  std::ranges::sort(std::span {identities}.first(count));
  const auto duplicates =
    std::ranges::unique(std::span {identities}.first(count));
  std::array<std::size_t, ExternalCount> result {};
  std::ranges::copy(
    std::span {identities}.first(count - duplicates.size()), result.begin());
  return result;
}

template<std::size_t NodeCount, std::size_t PortCount>
consteval
auto
sorted_node_order(const fiat::graph_analysis<NodeCount, PortCount>& analysis)
  -> std::array<std::size_t, NodeCount>
{
  std::array<std::size_t, NodeCount> topological_position {};
  for (const auto position : std::views::indices(NodeCount))
  {
    topological_position[ analysis.topological_order[ position ] ] = position;
  }
  std::array<std::size_t, NodeCount> order {};
  for (const auto index : std::views::indices(NodeCount))
  {
    order[ index ] = index;
  }
  std::ranges::sort(order, [ & ](std::size_t left, std::size_t right) -> bool {
    if (analysis.barrier_levels[ left ] != analysis.barrier_levels[ right ])
    {
      return analysis.barrier_levels[ left ] < analysis.barrier_levels[ right ];
    }
    return topological_position[ left ] < topological_position[ right ];
  });
  return order;
}

template<graph_source GraphSource>
inline constexpr auto graph_ports_of =
  flattened_ports(graph_of<GraphSource>.nodes);

template<graph_source GraphSource>
inline constexpr auto external_ids_of = external_allocation_ids<
  external_allocation_count(graph_ports_of<GraphSource>)
>(graph_ports_of<GraphSource>);

template<graph_source GraphSource, std::size_t NodeIndex, std::size_t PortIndex>
consteval
auto
external_index_of() -> std::size_t
{
  const auto& port =
    std::get<NodeIndex>(graph_of<GraphSource>.nodes).bound_ports[ PortIndex ];
  const auto found =
    std::ranges::find(external_ids_of<GraphSource>, port.allocation_identity);
  return static_cast<std::size_t>(
    std::ranges::distance(external_ids_of<GraphSource>.begin(), found));
}

template<
  graph_source GraphSource,
  class ExternalTuple,
  std::size_t NodeIndex,
  std::size_t... PortIndices
>
consteval
void
validate_node_port_types(std::index_sequence<PortIndices...>)
{
  constexpr auto graph = graph_of<GraphSource>;
  using node_type      = std::tuple_element_t<NodeIndex, decltype(graph.nodes)>;
  using ports          = typename node_type::ports;
  (
    [] -> void {
      constexpr auto node = std::get<NodeIndex>(graph_of<GraphSource>.nodes);
      if constexpr (
        node.bound_ports[ PortIndices ].region ==
        fiat::graph_buffer_region::external)
      {
        constexpr std::size_t external_index =
          external_index_of<GraphSource, NodeIndex, PortIndices>();
        using expected_type =
          typename std::tuple_element_t<PortIndices, ports>::element_type;
        using actual_type = std::tuple_element_t<external_index, ExternalTuple>;
        static_assert(
          std::same_as<actual_type, expected_type>,
          "vkpp::gpu graph external array element type must match its bound "
          "port");
      }
    }(),
    ...);
}

template<
  graph_source GraphSource,
  class ExternalTuple,
  std::size_t... NodeIndices
>
consteval
void
validate_graph_port_types(std::index_sequence<NodeIndices...>)
{
  constexpr auto graph = graph_of<GraphSource>;
  (validate_node_port_types<GraphSource, ExternalTuple, NodeIndices>(
     std::make_index_sequence<
       std::tuple_element_t<NodeIndices, decltype(graph.nodes)>::port_count
     > {}),
    ...);
}

[[nodiscard]]
constexpr
auto
is_runtime_lane(const fiat::graph_port& port) -> bool
{
  return port.region == fiat::graph_buffer_region::ping_pong &&
         port.bytes == 0UZ;
}

template<std::size_t PortCount>
struct runtime_lane_set
{
  std::array<std::size_t, PortCount> identities {};
  std::size_t                        count {};
};

template<std::size_t PortCount>
consteval
auto
runtime_lane_set_of(const std::array<fiat::graph_port, PortCount>& ports)
  -> runtime_lane_set<PortCount>
{
  runtime_lane_set<PortCount> result {};
  for (const auto& port : ports)
  {
    if (is_runtime_lane(port))
    {
      result.identities[ result.count ] = port.allocation_identity;
      ++result.count;
    }
  }
  const auto used = std::span {result.identities}.first(result.count);
  std::ranges::sort(used);
  result.count -= std::ranges::unique(used).size();
  return result;
}

template<std::size_t LaneCount, std::size_t PortCount>
struct runtime_lanes
{
  std::array<std::size_t, PortCount> lane_of_port {};
  std::array<std::size_t, LaneCount> element_bytes {};
};

template<std::size_t LaneCount, std::size_t PortCount>
consteval
auto
runtime_lanes_of(const std::array<fiat::graph_port, PortCount>& ports)
  -> runtime_lanes<LaneCount, PortCount>
{
  const auto set        = runtime_lane_set_of(ports);
  const auto identities = std::span {set.identities}.first(LaneCount);
  runtime_lanes<LaneCount, PortCount> result {};
  result.lane_of_port.fill(LaneCount);
  for (const auto port_index : std::views::indices(PortCount))
  {
    const auto& port = ports[ port_index ];
    if (!is_runtime_lane(port)) { continue; }
    const auto lane = static_cast<std::size_t>(std::ranges::distance(
      identities.begin(),
      std::ranges::find(identities, port.allocation_identity)));
    result.lane_of_port[ port_index ] = lane;
    result.element_bytes[ lane ] =
      std::max(result.element_bytes[ lane ], port.element_bytes);
  }
  return result;
}

template<std::size_t ExternalCount, std::size_t PortCount>
consteval
auto
external_indices(const std::array<fiat::graph_port, PortCount>& ports)
  -> std::array<std::size_t, PortCount>
{
  const auto external_ids = external_allocation_ids<ExternalCount>(ports);
  std::array<std::size_t, PortCount> result {};
  for (const auto port_index : std::views::indices(PortCount))
  {
    result[ port_index ] = static_cast<std::size_t>(std::ranges::distance(
      external_ids.begin(),
      std::ranges::find(external_ids, ports[ port_index ].allocation_identity)));
  }
  return result;
}

template<std::size_t PortCount>
struct graph_port_layout
{
  workspace_sizes                       requirements {};
  std::array<vk::DeviceSize, PortCount> offsets {};
  std::array<std::uint32_t, PortCount>  counts {};
};

template<std::size_t NodeCount, std::size_t PortCount>
consteval
auto
fixed_port_layout(
  const fiat::graph_analysis<NodeCount, PortCount>& analysis,
  const std::array<fiat::graph_port, PortCount>&    ports)
  -> graph_port_layout<PortCount>
{
  graph_port_layout<PortCount> layout {.requirements = analysis.requirements};
  for (const auto port_index : std::views::indices(PortCount))
  {
    const auto& port = ports[ port_index ];
    layout.offsets[ port_index ] =
      vk::DeviceSize {analysis.buffer_offsets[ port_index ]};
    if (port.element_bytes != 0UZ)
    {
      layout.counts[ port_index ] =
        narrow<std::uint32_t>(port.bytes / port.element_bytes);
    }
  }
  return layout;
}

template<class Node>
consteval
auto
is_bucket_counted_node(const Node& node) -> bool
{
  using stage_type = typename Node::stage_type;
  if constexpr (requires { stage_type::buckets; })
  {
    return std::ranges::any_of(
      node.bound_ports, [](const fiat::graph_port& port) -> bool {
        return port.counted_by_buckets;
      });
  }
  else
  {
    return false;
  }
}

template<graph_source GraphSource>
[[nodiscard]]
consteval
auto
bucket_counted_node() -> std::optional<std::size_t>
{
  constexpr auto graph = GraphSource {}();
  constexpr auto count = std::tuple_size_v<decltype(graph.nodes)>;
  return
    [ & ]<std::size_t... Index>(
      std::index_sequence<Index...>) -> std::optional<std::size_t> {
      std::optional<std::size_t> found {};
      (
        [ & ] -> void {
          if (found.has_value()) { return; }
          if (is_bucket_counted_node(std::get<Index>(graph.nodes)))
          {
            found = Index;
          }
        }(),
        ...);
      return found;
    }(std::make_index_sequence<count> {});
}

template<
  graph_source GraphSource,
  std::size_t  PortCount,
  std::size_t  ExternalCount
>
void
size_bucket_tables(
  graph_port_layout<PortCount>&                   layout,
  const std::array<std::uint32_t, ExternalCount>& external_counts,
  std::uint32_t                                   context_group_size)
{
  constexpr auto graph        = GraphSource {}();
  constexpr auto ports        = flattened_ports(graph.nodes);
  constexpr auto counted_node = bucket_counted_node<GraphSource>();
  if constexpr (counted_node.has_value())
  {
    constexpr auto node_count = std::tuple_size_v<decltype(graph.nodes)>;
    using node_type =
      std::tuple_element_t<*counted_node, decltype(graph.nodes)>;
    using stage_type           = typename node_type::stage_type;
    constexpr auto first_ports = std::apply(
      [](const auto&... node) -> std::array<std::size_t, node_count> {
        return node_first_ports<std::remove_cvref_t<decltype(node)>...>();
      },
      graph.nodes);
    constexpr std::size_t key_port {first_ports[ *counted_node ]};
    constexpr auto        key       = ports[ key_port ];
    const std::uint32_t   key_count = [ & ] -> std::uint32_t {
      if constexpr (key.region == fiat::graph_buffer_region::external)
      {
        constexpr auto external = external_indices<ExternalCount>(ports);
        return external_counts[ external[ key_port ] ];
      }
      else
      {
        return layout.counts[ key_port ];
      }
    }();
    const std::uint32_t tile = stage_tile_size<stage_type>(context_group_size);
    const std::size_t   table_words = std::saturating_mul(
      std::size_t {stage_type::buckets},
      std::size_t {divide_rounding_up(key_count, tile)});
    const std::uint32_t table_count = narrow<std::uint32_t>(table_words);
    const std::size_t   allocation_bytes =
      std::saturating_mul(table_words, sizeof(std::uint32_t));

    struct counted_allocation
    {
      std::size_t    identity {};
      vk::DeviceSize offset {};
    };

    std::array<counted_allocation, PortCount> placed {};
    std::size_t                               placed_count {};
    std::size_t table_end {layout.requirements.table_bytes};
    for (const auto port_index : std::views::indices(PortCount))
    {
      const auto& port = ports[ port_index ];
      if (
        !port.counted_by_buckets ||
        port.region != fiat::graph_buffer_region::table)
      {
        continue;
      }
      const auto placed_span = std::span {placed}.first(placed_count);
      const auto found       = std::ranges::find(
        placed_span, port.allocation_identity, &counted_allocation::identity);
      if (found == placed_span.end())
      {
        const std::size_t alignment = std::max(1UZ, port.element_bytes);
        const auto padded  = std::saturating_add(table_end, alignment - 1UZ);
        const auto aligned = padded - padded % alignment;
        placed[ placed_count ].identity = port.allocation_identity;
        placed[ placed_count ].offset   = vk::DeviceSize {aligned};
        ++placed_count;
        table_end = std::saturating_add(aligned, allocation_bytes);
        layout.offsets[ port_index ] = vk::DeviceSize {aligned};
      }
      else
      {
        layout.offsets[ port_index ] = found->offset;
      }
      layout.counts[ port_index ] = table_count;
    }
    layout.requirements.table_bytes = table_end;
  }
}

template<
  graph_source GraphSource,
  std::size_t  PortCount,
  std::size_t  ExternalCount
>
[[nodiscard]]
auto
graph_port_layout_of(
  const std::array<std::uint32_t, ExternalCount>& external_counts,
  std::uint32_t context_group_size) -> graph_port_layout<PortCount>
{
  constexpr auto graph      = GraphSource {}();
  constexpr auto ports      = flattened_ports(graph.nodes);
  constexpr auto fixed      = fixed_port_layout(graph.analysis, ports);
  constexpr auto lane_count = runtime_lane_set_of(ports).count;
  if constexpr (lane_count == 0UZ)
  {
    auto layout = graph_port_layout<PortCount> {fixed};
    size_bucket_tables<GraphSource>(
      layout, external_counts, context_group_size);
    return layout;
  }
  else
  {
    constexpr auto node_count  = std::tuple_size_v<decltype(graph.nodes)>;
    constexpr auto lanes       = runtime_lanes_of<lane_count>(ports);
    constexpr auto external    = external_indices<ExternalCount>(ports);
    constexpr auto first_ports = std::apply(
      [](const auto&... node) -> std::array<std::size_t, node_count> {
        return node_first_ports<std::remove_cvref_t<decltype(node)>...>();
      },
      graph.nodes);
    constexpr auto node_port_counts = std::apply(
      [](const auto&... node) -> std::array<std::size_t, node_count> {
        return {std::remove_cvref_t<decltype(node)>::port_count...};
      },
      graph.nodes);

    std::array<std::uint32_t, lane_count> lane_counts {};
    for (const auto node_index : graph.analysis.topological_order)
    {
      const std::size_t   first_port = first_ports[ node_index ];
      const std::size_t   first_lane = lanes.lane_of_port[ first_port ];
      const std::uint32_t dispatch_count =
        ports[ first_port ].region == fiat::graph_buffer_region::external
          ? external_counts[ external[ first_port ] ]
        : first_lane != lane_count
          ? lane_counts[ first_lane ]
          : fixed.counts[ first_port ];
      for (
        const auto port_index : std::views::iota(
          first_port, first_port + node_port_counts[ node_index ]))
      {
        const auto lane = lanes.lane_of_port[ port_index ];
        if (lane != lane_count && lane_counts[ lane ] == 0U)
        {
          lane_counts[ lane ] = dispatch_count;
        }
      }
    }

    auto        layout = fixed;
    std::size_t end    = layout.requirements.ping_pong_bytes;
    std::array<vk::DeviceSize, lane_count> lane_offsets {};
    for (const auto lane : std::views::indices(lane_count))
    {
      const std::size_t alignment = lanes.element_bytes[ lane ];
      const std::size_t offset =
        std::saturating_add(end, alignment - 1UZ) / alignment * alignment;
      lane_offsets[ lane ] = vk::DeviceSize {offset};
      end                  = std::saturating_add(
        offset,
        std::saturating_mul(std::size_t {lane_counts[ lane ]}, alignment));
    }
    layout.requirements.ping_pong_bytes = end;
    for (const auto port_index : std::views::indices(PortCount))
    {
      const auto lane = lanes.lane_of_port[ port_index ];
      if (lane == lane_count) { continue; }
      layout.offsets[ port_index ] = lane_offsets[ lane ];
      layout.counts[ port_index ]  = lane_counts[ lane ];
    }
    size_bucket_tables<GraphSource>(
      layout, external_counts, context_group_size);
    return layout;
  }
}

template<
  graph_source GraphSource,
  std::size_t  NodeIndex,
  std::size_t  FirstPort,
  std::size_t  ExternalCount,
  std::size_t  PortCount,
  std::size_t... PortIndices
>
[[nodiscard]]
auto
validate_node_sizes(
  const std::array<std::uint32_t, ExternalCount>&  external_counts,
  const std::array<vk::DeviceSize, ExternalCount>& external_bytes,
  const graph_port_layout<PortCount>&              layout,
  std::uint32_t                                    group_size,
  std::index_sequence<PortIndices...>) -> bool
{
  constexpr auto graph = GraphSource {}();
  constexpr auto node  = std::get<NodeIndex>(graph.nodes);
  using node_type      = std::tuple_element_t<NodeIndex, decltype(graph.nodes)>;
  using stage_type     = typename graph_node_traits<node_type>::stage_type;
  using element_type   = typename graph_node_traits<node_type>::element_type;
  constexpr auto sizes = stage_ports<element_type, stage_type>::sizes;
  static_assert(
    sizes.front() == 0U, "the first port of a stage sets the dispatch count");

  bool valid {true};
  (
    [ & ] -> void {
      constexpr auto port = node.bound_ports[ PortIndices ];
      if constexpr (port.region == fiat::graph_buffer_region::external)
      {
        constexpr std::size_t external_index =
          external_index_of<GraphSource, NodeIndex, PortIndices>();
        if (port.bytes != 0UZ && external_bytes[ external_index ] != port.bytes)
        {
          valid = false;
        }
      }
    }(),
    ...);
  if (!valid) { return false; }

  const std::array<std::uint32_t, node_type::port_count> port_counts {
    [ & ] -> std::uint32_t {
      constexpr auto port = node.bound_ports[ PortIndices ];
      if constexpr (port.region == fiat::graph_buffer_region::external)
      {
        return external_counts
          [ external_index_of<GraphSource, NodeIndex, PortIndices>() ];
      }
      else
      {
        return layout.counts[ FirstPort + PortIndices ];
      }
    }()...,
  };
  const std::uint32_t     count   = port_counts.front();
  constexpr std::uint32_t buckets = [] -> std::uint32_t {
    if constexpr (requires { stage_type::buckets; })
    {
      return stage_type::buckets;
    }
    else
    {
      return 0U;
    }
  }();
  const vk::DeviceSize minimum_table_bytes = std::saturating_mul(
    std::saturating_mul(
      vk::DeviceSize {buckets},
      vk::DeviceSize {divide_rounding_up(
        count, stage_tile_size<stage_type>(group_size))}),
    vk::DeviceSize {sizeof(std::uint32_t)});
  return std::ranges::all_of(
    std::views::zip(port_counts, sizes, node.bound_ports),
    [ & ](const auto& entry) -> bool {
      const auto& [ size, required, port ] = entry;
      if (port.region == fiat::graph_buffer_region::unbound) { return true; }
      const bool counted_table =
        port.counted_by_buckets &&
        port.region == fiat::graph_buffer_region::table;
      const vk::DeviceSize held_bytes {
        counted_table
          ? std::saturating_mul(std::size_t {size}, sizeof(std::uint32_t))
          : port.bytes
      };
      if (
        buckets != 0U &&
        port.region == fiat::graph_buffer_region::table &&
        required == 0U &&
        held_bytes < minimum_table_bytes)
      {
        return false;
      }
      if (counted_table && buckets != 0U) { return true; }
      if constexpr (stage_type::skeleton == fiat::skeleton_kind::contract)
      {
        return true;
      }
      return required != 0U
               ? size == required
               : port.bytes != 0UZ || size == count;
    });
}

template<
  graph_source GraphSource,
  std::size_t  NodeIndex,
  std::size_t  ExternalCount
>
[[nodiscard]]
auto
compact_temporary_offset(
  const auto& selected,
  const graph_port_layout<flattened_ports(GraphSource {}().nodes).size()>&
                                                  layout,
  const std::array<std::uint32_t, ExternalCount>& external_counts)
  -> vk::DeviceSize
{
  constexpr auto graph       = GraphSource {}();
  constexpr auto first_ports = std::apply(
    [ & ](const auto&... node)->std::array<std::size_t, sizeof...(node)> {
      return node_first_ports<std::remove_cvref_t<decltype(node)>...>();
    },
    graph.nodes);
  vk::DeviceSize offset {
    (vk::DeviceSize {graph.analysis.requirements.scratch_bytes} + 15UZ) /
    16UZ *
    16UZ
  };

  [ & ]<std::size_t... Index>(std::index_sequence<Index...>) -> void {
    (
      [ & ] -> void {
        if constexpr (Index < NodeIndex)
        {
          using earlier_node =
            std::tuple_element_t<Index, decltype(graph.nodes)>;
          using earlier_stage =
            typename graph_node_traits<earlier_node>::stage_type;
          if constexpr (earlier_stage::skeleton == fiat::skeleton_kind::compact)
          {
            const bool may_fall_back =
              earlier_stage::schedule.compact !=
                fiat::compact_method::fused_single_pass &&
              (earlier_stage::schedule.compact.has_value() ||
                select_compact_method(
                  selected, earlier_stage::schedule.items_per_invocation) ==
                  fiat::compact_method::fallback_chain);
            if (may_fall_back)
            {
              constexpr auto ports    = flattened_ports(graph.nodes);
              constexpr auto external = external_indices<ExternalCount>(ports);
              constexpr auto port     = first_ports[ Index ];
              const std::uint32_t temporary_count =
                ports[ port ].region == fiat::graph_buffer_region::external
                  ? external_counts[ external[ port ] ]
                  : layout.counts[ port ];
              const vk::DeviceSize bytes {
                vk::DeviceSize {temporary_count} * sizeof(std::uint32_t),
              };
              offset = (offset + bytes * 2UZ + 15UZ) / 16UZ * 16UZ;
            }
          }
        }
      }(),
      ...);
  }(std::make_index_sequence<NodeIndex> {});

  return offset;
}

template<graph_source GraphSource, std::size_t NodeIndex, class Context>
[[nodiscard]]
auto
record_graph_compact_fallback(
  vk::raii::CommandBuffer& command_buffer,
  Context&                 context,
  workspace&               workspace,
  vk::DeviceAddress        input,
  vk::DeviceAddress        output,
  vk::DeviceAddress        kept_count,
  vk::DeviceSize           temporary_offset,
  std::uint32_t            count) -> std::expected<void, error_t>
{
  constexpr auto graph = GraphSource {}();
  constexpr auto node  = std::get<NodeIndex>(graph.nodes);
  using stage_type     = typename graph_node_traits<
    std::tuple_element_t<NodeIndex, decltype(graph.nodes)>
  >::stage_type;
  using element_type = typename graph_node_traits<
    std::tuple_element_t<NodeIndex, decltype(graph.nodes)>
  >::element_type;
  const vk::DeviceAddress flags =
    workspace.address(workspace_region::scratch) + temporary_offset;
  const vk::DeviceAddress indices =
    flags + vk::DeviceAddress {count} * sizeof(std::uint32_t);

  const fiat::predicate_stage<typename stage_type::predicate_type>
    predicate_stage {.arguments = node.stage.arguments};

  record_barrier(command_buffer, compute_reuse);
  if (
    auto error = record_kernel<element_type>(
      command_buffer,
      context,
      predicate_stage,
      port_addresses<element_type, decltype(predicate_stage)> {input, flags},
      count);
    !error)
  {
    return error;
  }
  record_barrier(command_buffer, compute_reuse);

  const auto record_scan =
    [ & ](const auto& scan_stage) -> std::expected<void, error_t> {
    using scan_type = std::remove_cvref_t<decltype(scan_stage)>;
    const auto scan = resolve_scan_selection(
      context.device().selected_capabilities(),
      scan_type::schedule.scan,
      false,
      scan_type::schedule.items_per_invocation,
      sizeof(std::uint32_t));
    if (!scan) { return std::unexpected {scan.error()}; }
    if (*scan == fiat::scan_method::chained_scan)
    {
      clear_chained_workspace<scan_type>(
        command_buffer,
        context.group_size(),
        workspace,
        graph.analysis.workspace_offsets[ NodeIndex ].chained,
        count);
    }
    else
    {
      clear_scratch_counter(
        command_buffer,
        workspace,
        graph.analysis.workspace_offsets[ NodeIndex ].scratch);
    }
    const auto regions = node_region_addresses<scan_type>(
      workspace, graph.analysis.workspace_offsets[ NodeIndex ], *scan);
    return record_kernel<std::uint32_t>(
      command_buffer,
      context,
      scan_stage,
      port_addresses<std::uint32_t, scan_type> {
        flags,
        indices,
        regions.front(),
      },
      count,
      *scan);
  };
  if constexpr (stage_type::schedule.collective.has_value())
  {
    if (
      auto error = record_scan(
        fiat::exclusive_scan(fiat::plus {}, 0U) |
        fiat::forced_path<*stage_type::schedule.collective>);
      !error)
    {
      return error;
    }
  }
  else
  {
    if (
      auto error = record_scan(fiat::exclusive_scan(fiat::plus {}, 0U)); !error)
    {
      return error;
    }
  }
  record_barrier(command_buffer, compute_write_to_any_read);
  return record_kernel<element_type>(
    command_buffer,
    context,
    fiat::scatter(),
    port_addresses<element_type, fiat::scatter_stage> {
      input,
      output,
      flags,
      indices,
      kept_count,
    },
    count);
}

template<
  graph_source          GraphSource,
  std::size_t           NodeIndex,
  std::size_t           FirstPort,
  std::same_as<context> Context,
  std::size_t           ExternalCount,
  std::size_t           PortCount,
  std::size_t... PortIndices
>
[[nodiscard]]
auto
record_graph_node(
  vk::raii::CommandBuffer&                            command_buffer,
  Context&                                            context,
  workspace&                                          workspace,
  const std::array<vk::DeviceAddress, ExternalCount>& external_address,
  const std::array<std::uint32_t, ExternalCount>&     external_counts,
  const graph_port_layout<PortCount>&                 layout,
  std::uint32_t                                       grid_width,
  std::uint32_t                                       grid_height,
  std::uint32_t                                       inner_size,
  std::index_sequence<PortIndices...>) -> std::expected<void, error_t>
{
  constexpr auto graph = GraphSource {}();
  constexpr auto node  = std::get<NodeIndex>(graph.nodes);
  using node_type      = std::tuple_element_t<NodeIndex, decltype(graph.nodes)>;
  using stage_type     = typename graph_node_traits<node_type>::stage_type;
  using element_type   = typename graph_node_traits<node_type>::element_type;

  constexpr auto      first_port = node.bound_ports.front();
  const std::uint32_t count      = [ & ] -> std::uint32_t {
    if constexpr (first_port.region == fiat::graph_buffer_region::external)
    {
      return external_counts[ external_index_of<GraphSource, NodeIndex, 0UZ>() ];
    }
    else
    {
      return layout.counts[ FirstPort ];
    }
  }();

  std::optional<fiat::scan_method> effective_scan {};
  if constexpr (fiat::supports_chained_scan(stage_type::skeleton))
  {
    constexpr auto input_port  = node.bound_ports[ 0UZ ];
    constexpr auto output_port = node.bound_ports[ 1UZ ];
    bool           in_place {false};
    if constexpr (
      input_port.region == fiat::graph_buffer_region::external &&
      output_port.region == fiat::graph_buffer_region::external)
    {
      in_place =
        external_address[ external_index_of<GraphSource, NodeIndex, 0UZ>() ] ==
        external_address[ external_index_of<GraphSource, NodeIndex, 1UZ>() ];
    }
    else if constexpr (input_port.region == output_port.region)
    {
      in_place =
        layout.offsets[ FirstPort ] == layout.offsets[ FirstPort + 1UZ ];
    }
    const auto selected = resolve_scan_selection(
      context.device().selected_capabilities(),
      stage_type::schedule.scan,
      in_place,
      stage_type::schedule.items_per_invocation,
      sizeof(element_type));
    if (!selected) { return std::unexpected {selected.error()}; }
    effective_scan = *selected;
    if (*effective_scan == fiat::scan_method::chained_scan)
    {
      clear_chained_workspace<stage_type>(
        command_buffer,
        context.group_size(),
        workspace,
        graph.analysis.workspace_offsets[ NodeIndex ].chained,
        count);
    }
    else
    {
      clear_scratch_counter(
        command_buffer,
        workspace,
        graph.analysis.workspace_offsets[ NodeIndex ].scratch);
    }
  }
  else if constexpr (stage_type::skeleton == fiat::skeleton_kind::compact)
  {
    constexpr auto input_port  = node.bound_ports[ 0UZ ];
    constexpr auto output_port = node.bound_ports[ 1UZ ];
    bool           in_place {false};
    if constexpr (
      input_port.region == fiat::graph_buffer_region::external &&
      output_port.region == fiat::graph_buffer_region::external)
    {
      in_place =
        external_address[ external_index_of<GraphSource, NodeIndex, 0UZ>() ] ==
        external_address[ external_index_of<GraphSource, NodeIndex, 1UZ>() ];
    }
    else if constexpr (input_port.region == output_port.region)
    {
      in_place =
        layout.offsets[ FirstPort ] == layout.offsets[ FirstPort + 1UZ ];
    }
    const auto selected = resolve_compact_selection(
      context.device().selected_capabilities(),
      stage_type::schedule.compact,
      in_place,
      stage_type::schedule.items_per_invocation);
    if (!selected) { return std::unexpected {selected.error()}; }
    if (*selected == fiat::compact_method::fallback_chain)
    {
      const auto resolved = resolve_graph_node_addresses<NodeIndex, FirstPort>(
        workspace, node, graph.analysis, layout.offsets, std::nullopt);
      port_addresses<element_type, stage_type> addresses {};
      (
        [ & ] -> void {
          constexpr auto port = node.bound_ports[ PortIndices ];
          if constexpr (port.region == fiat::graph_buffer_region::external)
          {
            addresses[ PortIndices ] = external_address
              [ external_index_of<GraphSource, NodeIndex, PortIndices>() ];
          }
          else
          {
            addresses[ PortIndices ] = resolved.ports[ PortIndices ];
          }
        }(),
        ...);
      return record_graph_compact_fallback<GraphSource, NodeIndex>(
        command_buffer,
        context,
        workspace,
        addresses[ 0 ],
        addresses[ 1 ],
        addresses[ 2 ],
        compact_temporary_offset<GraphSource, NodeIndex>(
          context.device().selected_capabilities(), layout, external_counts),
        count);
    }
    clear_chained_workspace<stage_type>(
      command_buffer,
      context.group_size(),
      workspace,
      graph.analysis.workspace_offsets[ NodeIndex ].chained,
      count);
  }

  const auto resolved = resolve_graph_node_addresses<NodeIndex, FirstPort>(
    workspace, node, graph.analysis, layout.offsets, effective_scan);
  port_addresses<element_type, stage_type> addresses {};
  (
    [ & ] -> void {
      constexpr auto port = node.bound_ports[ PortIndices ];
      if constexpr (port.region == fiat::graph_buffer_region::external)
      {
        addresses[ PortIndices ] = external_address
          [ external_index_of<GraphSource, NodeIndex, PortIndices>() ];
      }
      else
      {
        addresses[ PortIndices ] = resolved.ports[ PortIndices ];
      }
    }(),
    ...);
  std::ranges::copy(
    resolved.regions,
    std::span {addresses}.last(resolved.regions.size()).begin());

  if constexpr (fiat::is_reduce_skeleton(stage_type::skeleton))
  {
    clear_scratch_counter(
      command_buffer,
      workspace,
      graph.analysis.workspace_offsets[ NodeIndex ].scratch);
  }
  return record_kernel<element_type>(
    command_buffer,
    context,
    node.stage,
    addresses,
    count,
    effective_scan,
    grid_width,
    grid_height,
    inner_size);
}

template<
  graph_source GraphSource,
  std::size_t  PortCount,
  std::size_t  ExternalCount
>
void
add_compact_fallback_bytes(
  const auto&                                     selected,
  graph_port_layout<PortCount>&                   layout,
  const std::array<std::uint32_t, ExternalCount>& external_counts)
{
  const vk::DeviceSize end = compact_temporary_offset<
    GraphSource,
    std::tuple_size_v<decltype(GraphSource {}().nodes)>
  >(selected, layout, external_counts);
  layout.requirements.scratch_bytes =
    std::max(layout.requirements.scratch_bytes, static_cast<std::size_t>(end));
}

export
template<
  std::same_as<context> Context,
  graph_source          GraphSource,
  fiat::scalar... Elements
>
[[nodiscard]]
auto
workspace_requirements(
  const Context& context, GraphSource, const device_array<Elements>&... arrays)
  -> workspace_sizes
{
  constexpr auto graph = GraphSource {}();
  constexpr auto ports = flattened_ports(graph.nodes);
  static_assert(
    sizeof...(Elements) == external_allocation_count(ports),
    "vkpp::gpu graph lowering expects one device_array per external "
    "allocation");
  const std::array<std::uint32_t, sizeof...(Elements)> external_counts {
    arrays.size()...,
  };
  auto layout = graph_port_layout_of<GraphSource, ports.size()>(
    external_counts, context.group_size());
  add_compact_fallback_bytes<GraphSource>(
    context.device().selected_capabilities(), layout, external_counts);
  return layout.requirements;
}

export
template<
  std::same_as<context> Context,
  graph_source          GraphSource,
  fiat::scalar... Elements
>
[[nodiscard]]
auto
record(
  vk::raii::CommandBuffer& command_buffer,
  Context&                 context,
  GraphSource              source,
  workspace&               workspace,
  const device_array<Elements>&... arrays) -> std::expected<void, error_t>
{
  constexpr auto graph = GraphSource {}();
  static_assert(
    !has_contract(graph),
    "this fiat graph is a contraction; pass vkpp::gpu::matrix views");
  return record_graph(
    command_buffer, context, source, workspace, 0U, 0U, 0U, arrays...);
}

template<
  std::same_as<context> Context,
  graph_source          GraphSource,
  fiat::scalar... Elements
>
[[nodiscard]]
auto
record_graph(
  vk::raii::CommandBuffer& command_buffer,
  Context&                 context,
  GraphSource,
  workspace&    workspace,
  std::uint32_t grid_width,
  std::uint32_t grid_height,
  std::uint32_t inner_size,
  const device_array<Elements>&... arrays) -> std::expected<void, error_t>
{
  constexpr auto graph          = GraphSource {}();
  constexpr auto node_count     = std::tuple_size_v<decltype(graph.nodes)>;
  constexpr auto ports          = flattened_ports(graph.nodes);
  constexpr auto external_count = external_allocation_count(ports);

  static_assert(
    !graph.analysis.final_allocation ||
      graph.analysis.final_allocation->region ==
        fiat::graph_buffer_region::external,
    "vkpp::gpu writes ping-pong results in place; use an even pass count");
  static_assert(
    sizeof...(Elements) == external_count,
    "vkpp::gpu graph lowering expects one device_array per external "
    "allocation");
  if constexpr (sizeof...(Elements) == external_count)
  {
    validate_graph_port_types<GraphSource, std::tuple<Elements...>>(
      std::make_index_sequence<node_count> {});
  }

  const std::array<std::uint32_t, sizeof...(Elements)> external_counts {
    arrays.size()...,
  };
  const std::array<vk::DeviceSize, sizeof...(Elements)> external_bytes {
    arrays.size_bytes()...,
  };
  auto layout = graph_port_layout_of<GraphSource, ports.size()>(
    external_counts, context.group_size());
  add_compact_fallback_bytes<GraphSource>(
    context.device().selected_capabilities(), layout, external_counts);
  if (!covers(workspace.sizes(), layout.requirements))
  {
    return std::unexpected {make_app_error(app_error_code::invalid_data_size)};
  }

  constexpr auto first_ports = std::apply(
    [](const auto&... node) -> std::array<std::size_t, node_count> {
      return node_first_ports<std::remove_cvref_t<decltype(node)>...>();
    },
    graph.nodes);
  const bool sizes_valid =
    [ & ]<std::size_t... NodeIndices>(std::index_sequence<NodeIndices...>)
    -> bool {
    return (
      validate_node_sizes<GraphSource, NodeIndices, first_ports[ NodeIndices ]>(
        external_counts,
        external_bytes,
        layout,
        context.group_size(),
        std::make_index_sequence<
          std::tuple_element_t<NodeIndices, decltype(graph.nodes)>::port_count
        > {}) &&
      ...);
  }(std::make_index_sequence<node_count> {});
  if (!sizes_valid)
  {
    return std::unexpected {make_app_error(app_error_code::invalid_data_size)};
  }

  const std::array bound_external {
    arrays.addressed_view(context.device())
      .transform([](const auto& view) -> vk::DeviceAddress {
        return view.device_address();
      })...,
  };
  std::array<vk::DeviceAddress, sizeof...(Elements)> external_addresses {};
  for (const auto index : std::views::indices(bound_external.size()))
  {
    if (!bound_external[ index ])
    {
      return std::unexpected {bound_external[ index ].error()};
    }
    external_addresses[ index ] = *bound_external[ index ];
  }

  constexpr auto order = sorted_node_order(graph.analysis);

  std::expected<void, error_t> status {};
  [ & ]<std::size_t... Steps>(std::index_sequence<Steps...>) -> void {
    (
      [ & ] -> void {
        if (!status) { return; }
        constexpr std::size_t node_index = order[ Steps ];
        if constexpr (
          Steps > 0UZ &&
          graph.analysis.barrier_levels[ order[ Steps ] ] !=
            graph.analysis.barrier_levels[ order[ Steps - 1UZ ] ])
        {
          record_barrier(command_buffer, compute_reuse);
        }
        using node_type =
          std::tuple_element_t<node_index, decltype(graph.nodes)>;
        status = record_graph_node<
          GraphSource,
          node_index,
          first_ports[ node_index ]
        >(command_buffer,
          context,
          workspace,
          external_addresses,
          external_counts,
          layout,
          grid_width,
          grid_height,
          inner_size,
          std::make_index_sequence<node_type::port_count> {});
      }(),
      ...);
  }(std::make_index_sequence<node_count> {});
  return status;
}

export
template<
  std::same_as<context> Context,
  graph_source          GraphSource,
  fiat::scalar... Elements
>
[[nodiscard]]
auto
run(
  Context&    context,
  GraphSource source,
  workspace&  workspace,
  const device_array<Elements>&... arrays) -> std::expected<void, error_t>
{
  return submit_and_wait(
    context,
    [ & ](
      vk::raii::CommandBuffer& command_buffer) -> std::expected<void, error_t> {
      if (
        auto error =
          record(command_buffer, context, source, workspace, arrays...);
        !error)
      {
        return error;
      }
      record_barrier(command_buffer, compute_write_to_any_read);
      return {};
    });
}

export
template<
  std::same_as<context> Context,
  graph_source          GraphSource,
  fiat::scalar... Elements
>
[[nodiscard]]
auto
execute(
  Context& context, GraphSource source, const device_array<Elements>&... arrays)
  -> std::expected<void, error_t>
{
  constexpr auto graph = GraphSource {}();
  static_assert(
    !has_ping_pong(graph),
    "this fiat graph uses ping-pong buffers; size a workspace with "
    "vkpp::gpu::workspace_requirements, allocate it and call vkpp::gpu::run");
  static_assert(
    covers(default_workspace_sizes, graph.analysis.requirements),
    "this fiat graph exceeds the default workspace; allocate a workspace and "
    "call vkpp::gpu::run");
  return run(context, source, context.default_workspace(), arrays...);
}

export template<fiat::scalar Element>
class grid_view
{
public:
  using element_type = Element;

  constexpr grid_view(
    device_array<Element>& array,
    std::uint32_t          width,
    std::uint32_t          height) noexcept
  : array_ {array}, width_ {width}, height_ {height}
  {}

  [[nodiscard]]
  constexpr
  auto
  array() const noexcept -> device_array<Element>&
  { return array_; }

  [[nodiscard]]
  constexpr
  auto
  width() const noexcept -> std::uint32_t
  { return width_; }

  [[nodiscard]]
  constexpr
  auto
  height() const noexcept -> std::uint32_t
  { return height_; }

private:
  device_array<Element>& array_;
  std::uint32_t          width_ {};
  std::uint32_t          height_ {};
};

export
template<fiat::scalar Element>
constexpr auto
grid(
  device_array<Element>& array,
  std::uint32_t          width,
  std::uint32_t          height) noexcept -> grid_view<Element>
{ return grid_view<Element> {array, width, height}; }

template<fiat::scalar... Elements>
[[nodiscard]]
auto
grid_extents_match(const grid_view<Elements>&... grids) -> bool
{
  if constexpr (sizeof...(Elements) == 0UZ) { return false; }
  else
  {
    const std::array<std::uint32_t, sizeof...(Elements)> widths {
      grids.width()...,
    };
    const std::array<std::uint32_t, sizeof...(Elements)> heights {
      grids.height()...,
    };
    const std::array<std::uint32_t, sizeof...(Elements)> counts {
      grids.array().size()...,
    };
    const std::uint32_t width  = widths.front();
    const std::uint32_t height = heights.front();
    return width >= 1U &&
           height >= 1U &&
           std::uint64_t {width} * height <=
             std::numeric_limits<std::uint32_t>::max() &&
           std::ranges::all_of(
             widths,
             [ width ](std::uint32_t value) -> bool { return value == width; }) &&
           std::ranges::all_of(
             heights,
             [ height ](std::uint32_t value) -> bool {
               return value == height;
             }) &&
           std::ranges::all_of(counts, [ & ](std::uint32_t value) -> bool {
             return std::uint64_t {value} == std::uint64_t {width} * height;
           });
  }
}

export
template<
  std::same_as<context> Context,
  graph_source          GraphSource,
  fiat::scalar... Elements
>
[[nodiscard]]
auto
record(
  vk::raii::CommandBuffer& command_buffer,
  Context&                 context,
  GraphSource              source,
  workspace&               workspace,
  const grid_view<Elements>&... grids) -> std::expected<void, error_t>
{
  constexpr auto graph = GraphSource {}();
  static_assert(
    !has_contract(graph),
    "this fiat graph is a contraction; pass vkpp::gpu::matrix views");

  if (!grid_extents_match(grids...))
  {
    return std::unexpected {make_app_error(app_error_code::invalid_data_size)};
  }

  const std::array<std::uint32_t, sizeof...(Elements)> widths {
    grids.width()...,
  };
  const std::array<std::uint32_t, sizeof...(Elements)> heights {
    grids.height()...,
  };
  return record_graph(
    command_buffer,
    context,
    source,
    workspace,
    widths.front(),
    heights.front(),
    0U,
    grids.array()...);
}

export
template<
  std::same_as<context> Context,
  graph_source          GraphSource,
  fiat::scalar... Elements
>
[[nodiscard]]
auto
run(
  Context&    context,
  GraphSource source,
  workspace&  workspace,
  const grid_view<Elements>&... grids) -> std::expected<void, error_t>
{
  return submit_and_wait(
    context,
    [ & ](
      vk::raii::CommandBuffer& command_buffer) -> std::expected<void, error_t> {
      if (
        auto error =
          record(command_buffer, context, source, workspace, grids...);
        !error)
      {
        return error;
      }
      record_barrier(command_buffer, compute_write_to_any_read);
      return {};
    });
}

export
template<
  std::same_as<context> Context,
  graph_source          GraphSource,
  fiat::scalar... Elements
>
[[nodiscard]]
auto
execute(
  Context& context, GraphSource source, const grid_view<Elements>&... grids)
  -> std::expected<void, error_t>
{
  constexpr auto graph = GraphSource {}();
  static_assert(
    !has_ping_pong(graph),
    "this fiat graph uses ping-pong buffers; size a workspace with "
    "vkpp::gpu::workspace_requirements, allocate it and call "
    "vkpp::gpu::run");
  static_assert(
    covers(default_workspace_sizes, graph.analysis.requirements),
    "this fiat graph exceeds the default workspace; allocate a workspace and "
    "call vkpp::gpu::run");
  return run(context, source, context.default_workspace(), grids...);
}

export
template<
  std::same_as<context> Context,
  graph_source          GraphSource,
  fiat::scalar... Elements
>
[[nodiscard]]
auto
workspace_requirements(
  const Context& context,
  GraphSource    source,
  const grid_view<Elements>&... grids) -> workspace_sizes
{ return workspace_requirements(context, source, grids.array()...); }

export template<fiat::scalar Element>
class matrix_view
{
public:
  using element_type = Element;

  constexpr matrix_view(
    device_array<Element>& array,
    std::uint32_t          rows,
    std::uint32_t          columns) noexcept
  : array_ {array}, rows_ {rows}, columns_ {columns}
  {}

  [[nodiscard]]
  constexpr
  auto
  array() const noexcept -> device_array<Element>&
  { return array_; }

  [[nodiscard]]
  constexpr
  auto
  rows() const noexcept -> std::uint32_t
  { return rows_; }

  [[nodiscard]]
  constexpr
  auto
  columns() const noexcept -> std::uint32_t
  { return columns_; }

private:
  device_array<Element>& array_;
  std::uint32_t          rows_ {};
  std::uint32_t          columns_ {};
};

export
template<fiat::scalar Element>
constexpr auto
matrix(
  device_array<Element>& array,
  std::uint32_t          rows,
  std::uint32_t          columns) noexcept -> matrix_view<Element>
{ return matrix_view<Element> {array, rows, columns}; }

template<fiat::scalar Left, fiat::scalar Right, fiat::scalar Output>
[[nodiscard]]
auto
matrix_extents_match(
  const matrix_view<Left>&   left,
  const matrix_view<Right>&  right,
  const matrix_view<Output>& output) -> bool
{
  const std::uint32_t output_rows    = left.rows();
  const std::uint32_t inner_size     = left.columns();
  const std::uint32_t output_columns = right.columns();
  const auto fits = [](std::uint32_t rows, std::uint32_t columns) -> bool {
    return rows >= 1U &&
           columns >= 1U &&
           std::uint64_t {rows} * columns <=
             std::numeric_limits<std::uint32_t>::max();
  };
  return fits(output_rows, inner_size) &&
         fits(inner_size, output_columns) &&
         fits(output_rows, output_columns) &&
         right.rows() == inner_size &&
         output.rows() == output_rows &&
         output.columns() == output_columns &&
         std::uint64_t {left.array().size()} ==
           std::uint64_t {output_rows} * inner_size &&
         std::uint64_t {right.array().size()} ==
           std::uint64_t {inner_size} * output_columns &&
         std::uint64_t {output.array().size()} ==
           std::uint64_t {output_rows} * output_columns;
}

export
template<
  std::same_as<context> Context,
  graph_source          GraphSource,
  fiat::scalar          Left,
  fiat::scalar          Right,
  fiat::scalar          Output
>
[[nodiscard]]
auto
record(
  vk::raii::CommandBuffer&   command_buffer,
  Context&                   context,
  GraphSource                source,
  workspace&                 workspace,
  const matrix_view<Left>&   left,
  const matrix_view<Right>&  right,
  const matrix_view<Output>& output) -> std::expected<void, error_t>
{
  constexpr auto graph = GraphSource {}();
  static_assert(
    has_contract(graph),
    "vkpp::gpu::matrix views are the arguments of a contraction graph");
  if (!matrix_extents_match(left, right, output))
  {
    return std::unexpected {make_app_error(app_error_code::invalid_data_size)};
  }

  return record_graph(
    command_buffer,
    context,
    source,
    workspace,
    right.columns(),
    left.rows(),
    left.columns(),
    left.array(),
    right.array(),
    output.array());
}

export
template<
  std::same_as<context> Context,
  graph_source          GraphSource,
  fiat::scalar          Left,
  fiat::scalar          Right,
  fiat::scalar          Output
>
[[nodiscard]]
auto
run(
  Context&                   context,
  GraphSource                source,
  workspace&                 workspace,
  const matrix_view<Left>&   left,
  const matrix_view<Right>&  right,
  const matrix_view<Output>& output) -> std::expected<void, error_t>
{
  return submit_and_wait(
    context,
    [ & ](
      vk::raii::CommandBuffer& command_buffer) -> std::expected<void, error_t> {
      if (
        auto error = record(
          command_buffer, context, source, workspace, left, right, output);
        !error)
      {
        return error;
      }
      record_barrier(command_buffer, compute_write_to_any_read);
      return {};
    });
}

export
template<
  std::same_as<context> Context,
  graph_source          GraphSource,
  fiat::scalar          Left,
  fiat::scalar          Right,
  fiat::scalar          Output
>
[[nodiscard]]
auto
execute(
  Context&                   context,
  GraphSource                source,
  const matrix_view<Left>&   left,
  const matrix_view<Right>&  right,
  const matrix_view<Output>& output) -> std::expected<void, error_t>
{
  constexpr auto graph = GraphSource {}();
  static_assert(
    !has_ping_pong(graph),
    "this fiat graph uses ping-pong buffers; size a workspace with "
    "vkpp::gpu::workspace_requirements, allocate it and call vkpp::gpu::run");
  static_assert(
    covers(default_workspace_sizes, graph.analysis.requirements),
    "this fiat graph exceeds the default workspace; allocate a workspace and "
    "call vkpp::gpu::run");

  return run(context, source, context.default_workspace(), left, right, output);
}

export
template<
  std::same_as<context> Context,
  graph_source          GraphSource,
  fiat::scalar          Left,
  fiat::scalar          Right,
  fiat::scalar          Output
>
[[nodiscard]]
auto
workspace_requirements(
  const Context&             context,
  GraphSource                source,
  const matrix_view<Left>&   left,
  const matrix_view<Right>&  right,
  const matrix_view<Output>& output) -> workspace_sizes
{
  return workspace_requirements(
    context, source, left.array(), right.array(), output.array());
}

} // namespace vkpp::gpu
