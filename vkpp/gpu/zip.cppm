export module vkpp.gpu:zip;

import std;
import vulkan;
import fiat;

import vkpp.error;
import :workspace;
import :execute;

namespace vkpp::gpu
{

export template<fiat::scalar Element>
class device_array;

export template<fiat::scalar Key, fiat::scalar... Companions>
struct zipped_view
{
  static_assert(
    sizeof...(Companions) <= 1UZ,
    "vkpp::gpu::zipped_view carries at most one companion");

  const device_array<Key>&                       keys;
  std::tuple<const device_array<Companions>&...> companions;
};

export
template<fiat::scalar Key, fiat::scalar Companion>
[[nodiscard]]
auto
zip(
  const device_array<Key>&       keys,
  const device_array<Companion>& companion) noexcept
  -> zipped_view<Key, Companion>
{ return {.keys = keys, .companions = {companion}}; }

export template<fiat::scalar Key, fiat::scalar... Companions>
class zipped_arrays
{
  static_assert(
    sizeof...(Companions) <= 1UZ,
    "vkpp::gpu::zipped_arrays carries at most one companion");

public:
  [[nodiscard]]
  auto
  view() const noexcept -> zipped_view<Key, Companions...>
  {
    return std::apply(
      [ this ](const auto&... companion) -> zipped_view<Key, Companions...> {
        return {.keys = keys_, .companions = {companion...}};
      },
      companions_);
  }

private:
  device_array<Key>                       keys_;
  std::tuple<device_array<Companions>...> companions_;
};

export template<fiat::scalar Element>
struct double_buffer
{
  std::size_t source_allocation {};
  std::size_t exchange_allocation {};
  std::size_t bytes {};

  [[nodiscard]]
  constexpr
  auto
  input(std::uint32_t pass, std::size_t identity) const
    -> fiat::graph_buffer<Element>
  {
    const bool even_pass {pass % 2U == 0U};
    return {
      .identity = identity,
      .allocation_identity = even_pass ? source_allocation : exchange_allocation,
      .bytes = bytes,
      .region =
        even_pass
          ? fiat::graph_buffer_region::external
          : fiat::graph_buffer_region::ping_pong,
      .initially_available = pass == 0U,
    };
  }

  [[nodiscard]]
  constexpr
  auto
  output(std::uint32_t pass, std::size_t identity) const
    -> fiat::graph_buffer<Element>
  {
    const bool even_pass {pass % 2U == 0U};
    return {
      .identity = identity,
      .allocation_identity = even_pass ? exchange_allocation : source_allocation,
      .bytes = bytes,
      .region =
        even_pass
          ? fiat::graph_buffer_region::ping_pong
          : fiat::graph_buffer_region::external,
      .initially_available = false,
    };
  }
};

export
template<
  std::same_as<context> Context,
  graph_source          GraphSource,
  fiat::scalar          Key,
  fiat::scalar... Companions,
  fiat::scalar... Elements
>
[[nodiscard]]
auto
record(
  vk::raii::CommandBuffer&               command_buffer,
  Context&                               context,
  GraphSource                            source,
  workspace&                             workspace,
  const zipped_view<Key, Companions...>& zipped,
  const device_array<Elements>&... arrays) -> std::expected<void, error_t>
{
  return std::apply(
    [ & ](const auto&... companion) -> std::expected<void, error_t> {
      return record(
        command_buffer,
        context,
        source,
        workspace,
        zipped.keys,
        companion...,
        arrays...);
    },
    zipped.companions);
}

export
template<
  std::same_as<context> Context,
  graph_source          GraphSource,
  fiat::scalar          Key,
  fiat::scalar... Companions,
  fiat::scalar... Elements
>
[[nodiscard]]
auto
run(
  Context&                               context,
  GraphSource                            source,
  workspace&                             workspace,
  const zipped_view<Key, Companions...>& zipped,
  const device_array<Elements>&... arrays) -> std::expected<void, error_t>
{
  return std::apply(
    [ & ](const auto&... companion) -> std::expected<void, error_t> {
      return run(
        context, source, workspace, zipped.keys, companion..., arrays...);
    },
    zipped.companions);
}

} // namespace vkpp::gpu
