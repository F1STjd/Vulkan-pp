export module vkpp.gpu:execute;

import std;
import vulkan;
import fiat;

import vkpp.error;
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

template<graph_source GraphSource, std::size_t NodeIndex, std::size_t PortIndex>
consteval
auto
external_index_of() -> std::size_t
{
  constexpr auto graph = GraphSource {}();
  constexpr auto ports = flattened_ports(graph.nodes);
  constexpr auto external_ids =
    external_allocation_ids<external_allocation_count(ports)>(ports);
  const auto& port  = std::get<NodeIndex>(graph.nodes).bound_ports[ PortIndex ];
  const auto  found = std::ranges::find(external_ids, port.allocation_identity);
  return static_cast<std::size_t>(
    std::ranges::distance(external_ids.begin(), found));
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
  constexpr auto graph = GraphSource {}();
  using node_type      = std::tuple_element_t<NodeIndex, decltype(graph.nodes)>;
  using ports          = typename node_type::ports;
  (
    [] -> void {
      constexpr auto node = std::get<NodeIndex>(GraphSource {}().nodes);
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
  constexpr auto graph = GraphSource {}();
  (validate_node_port_types<GraphSource, ExternalTuple, NodeIndices>(
     std::make_index_sequence<
       std::tuple_element_t<NodeIndices, decltype(graph.nodes)>::port_count
     > {}),
    ...);
}

template<
  graph_source GraphSource,
  std::size_t  NodeIndex,
  std::size_t  ExternalCount,
  std::size_t... PortIndices
>
[[nodiscard]]
auto
validate_node_sizes(
  const std::array<std::uint32_t, ExternalCount>&  external_counts,
  const std::array<vk::DeviceSize, ExternalCount>& external_bytes,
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
        return static_cast<std::uint32_t>(port.bytes / port.element_bytes);
      }
    }()...,
  };
  const std::uint32_t count = port_counts.front();
  return std::ranges::equal(
    port_counts,
    sizes,
    [ & ](std::uint32_t size, std::uint32_t required) -> bool {
      return size == (required == 0U ? count : required);
    });
}

template<
  graph_source          GraphSource,
  std::size_t           NodeIndex,
  std::size_t           FirstPort,
  std::same_as<context> Context,
  std::size_t           ExternalCount,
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
  std::index_sequence<PortIndices...>) -> std::expected<void, error_t>
{
  constexpr auto graph = GraphSource {}();
  constexpr auto node  = std::get<NodeIndex, decltype(graph.nodes)>;
  using node_type      = std::tuple_element_t<NodeIndex, decltype(graph.nodes)>;
  using stage_type     = typename graph_node_traits<node_type>::stage_type;
  using element_type   = typename graph_node_traits<node_type>::element_type;

  const auto resolved = resolve_graph_node_addresses<NodeIndex, FirstPort>(
    workspace, node, graph.analysis);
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

  constexpr auto      first_port = node.bound_ports.front();
  const std::uint32_t count      = [ & ] -> std::uint32_t {
    if constexpr (first_port.region == fiat::graph_buffer_region::external)
    {
      return external_counts[ external_index_of<GraphSource, NodeIndex, 0UZ>() ];
    }
    else
    {
      return static_cast<std::uint32_t>(
        first_port.bytes / first_port.element_bytes);
    }
  }();
  return record_kernel<element_type>(
    command_buffer, context, node.stage, addresses, count);
}

} // namespace vkpp::gpu
