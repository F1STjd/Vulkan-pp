export module vkpp.gpu:recorder;

import std;
import vulkan;
import fiat;

import vkpp.error;
import vkpp.integer;
import vkpp.capabilities;
import vkpp.command;
import vkpp.command.record;
import vkpp.query;
import vkpp.pipeline.compute;
import :workspace;

namespace vkpp::gpu
{

export class context;

export template<fiat::scalar Element>
class device_array;

inline constexpr vk::MemoryBarrier2 compute_write_to_any_read {
  .srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
  .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
  .dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
  .dstAccessMask = vk::AccessFlagBits2::eMemoryRead,
};

inline constexpr vk::MemoryBarrier2 compute_reuse {
  .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
  .srcAccessMask =
    vk::AccessFlagBits2::eShaderStorageRead |
    vk::AccessFlagBits2::eShaderStorageWrite,
  .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
  .dstAccessMask =
    vk::AccessFlagBits2::eShaderStorageRead |
    vk::AccessFlagBits2::eShaderStorageWrite,
};

inline constexpr vk::MemoryBarrier2 compute_write_to_copy_read {
  .srcStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
  .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite,
  .dstStageMask  = vk::PipelineStageFlagBits2::eCopy,
  .dstAccessMask = vk::AccessFlagBits2::eTransferRead,
};

inline constexpr vk::MemoryBarrier2 copy_write_to_compute {
  .srcStageMask  = vk::PipelineStageFlagBits2::eCopy,
  .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
  .dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
  .dstAccessMask =
    vk::AccessFlagBits2::eShaderStorageRead |
    vk::AccessFlagBits2::eShaderStorageWrite,
};

inline constexpr vk::MemoryBarrier2 transfer_write_to_compute {
  .srcStageMask  = vk::PipelineStageFlagBits2::eAllTransfer,
  .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
  .dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
  .dstAccessMask =
    vk::AccessFlagBits2::eShaderStorageRead |
    vk::AccessFlagBits2::eShaderStorageWrite,
};

inline constexpr vk::MemoryBarrier2 compute_to_transfer_write {
  .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
  .srcAccessMask =
    vk::AccessFlagBits2::eShaderStorageRead |
    vk::AccessFlagBits2::eShaderStorageWrite,
  .dstStageMask  = vk::PipelineStageFlagBits2::eAllTransfer,
  .dstAccessMask = vk::AccessFlagBits2::eTransferWrite,
};

inline constexpr vk::MemoryBarrier2 copy_write_to_host_read {
  .srcStageMask  = vk::PipelineStageFlagBits2::eCopy,
  .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
  .dstStageMask  = vk::PipelineStageFlagBits2::eHost,
  .dstAccessMask = vk::AccessFlagBits2::eHostRead,
};

inline
void
record_barrier(
  vk::raii::CommandBuffer& command_buffer, const vk::MemoryBarrier2& barrier)
{
  command_buffer.pipelineBarrier2({
    .memoryBarrierCount = 1U,
    .pMemoryBarriers    = &barrier,
  });
}

template<
  std::same_as<context>                    Context,
  std::invocable<vk::raii::CommandBuffer&> Record
>
  requires std::same_as<
    std::invoke_result_t<Record&, vk::raii::CommandBuffer&>,
    std::expected<void, error_t>
  >
[[nodiscard]]
auto
submit_and_wait(Context& context, Record&& record)
  -> std::expected<void, error_t>
{
  single_time_submit submit {
    context.pool(),
    context.device().device(),
    context.device().graphics_queue(),
  };
  return submit.begin()
    .and_then([ & ] -> std::expected<void, error_t> {
      return std::invoke(record, submit.command_buffer());
    })
    .and_then([ & ] -> std::expected<void, error_t> {
      return submit.end_and_submit(upload::wait_idle);
    });
}

struct cooperative_matrix_tile
{
  std::uint32_t rows {};
  std::uint32_t columns {};
  std::uint32_t inner {};
};

[[nodiscard]]
constexpr
auto
cooperative_matrix_tile_score(const cooperative_matrix_tile& tile) noexcept
  -> std::uint64_t
{ return std::uint64_t {tile.rows} * tile.columns * tile.inner; }

[[nodiscard]]
inline
auto
choose_cooperative_matrix_tile(const compute_capabilities& capabilities)
  -> std::optional<cooperative_matrix_tile>
{
  if (
    !capabilities.cooperative_matrix ||
    !capabilities.shader_float16 ||
    !capabilities.storage_buffer_16_bit_access ||
    !capabilities.compute_full_subgroups ||
    capabilities.subgroup_size == 0U ||
    capabilities.minimum_subgroup_size != capabilities.maximum_subgroup_size)
  {
    return std::nullopt;
  }

  std::optional<cooperative_matrix_tile> chosen {};
  for (const auto& property : capabilities.cooperative_matrix_properties)
  {
    if (
      property.AType != vk::ComponentTypeKHR::eFloat16 ||
      property.BType != vk::ComponentTypeKHR::eFloat16 ||
      property.CType != vk::ComponentTypeKHR::eFloat32 ||
      property.ResultType != vk::ComponentTypeKHR::eFloat32 ||
      property.scope != vk::ScopeKHR::eSubgroup ||
      property.saturatingAccumulation == vk::True ||
      property.MSize == 0U ||
      property.NSize == 0U ||
      property.KSize == 0U)
    {
      continue;
    }

    const cooperative_matrix_tile candidate {
      .rows    = property.MSize,
      .columns = property.NSize,
      .inner   = property.KSize,
    };
    const bool preferred =
      candidate.rows == 16U &&
      candidate.columns == 16U &&
      candidate.inner == 16U;
    if (!chosen)
    {
      chosen = candidate;
      continue;
    }
    const bool chosen_preferred =
      chosen->rows == 16U && chosen->columns == 16U && chosen->inner == 16U;
    if (chosen_preferred) { continue; }
    if (
      preferred ||
      cooperative_matrix_tile_score(candidate) >
        cooperative_matrix_tile_score(*chosen))
    {
      chosen = candidate;
    }
  }
  return chosen;
}

template<class Stage>
constexpr
auto
stage_group_size(std::uint32_t context_group_size) noexcept -> std::uint32_t
{
  if constexpr (requires { Stage::schedule.group_size; })
  {
    if (Stage::schedule.group_size != 0U) { return Stage::schedule.group_size; }
  }
  return context_group_size;
}

template<class Stage>
constexpr
auto
stage_tile_size(std::uint32_t context_group_size) noexcept -> std::uint32_t
{
  return stage_group_size<Stage>(context_group_size) *
         Stage::schedule.items_per_invocation;
}

template<class Stage>
void
clear_chained_workspace(
  vk::raii::CommandBuffer& command_buffer,
  std::uint32_t            context_group_size,
  const workspace&         workspace,
  std::size_t              chained_offset,
  std::uint32_t            count)
{
  const std::uint32_t tiles =
    divide_rounding_up(count, stage_tile_size<Stage>(context_group_size));
  const vk::DeviceSize bytes {
    vk::DeviceSize {4U} + vk::DeviceSize {8U} * tiles,
  };
  record_barrier(command_buffer, compute_to_transfer_write);
  command_buffer.fillBuffer(
    workspace.buffer().buffer(),
    workspace.offset(workspace_region::chained) +
      vk::DeviceSize {chained_offset},
    bytes,
    0U);
  record_barrier(command_buffer, transfer_write_to_compute);
}

void
clear_scratch_counter(
  vk::raii::CommandBuffer& command_buffer,
  const workspace&         workspace,
  std::size_t              scratch_offset)
{
  record_barrier(command_buffer, compute_to_transfer_write);
  command_buffer.fillBuffer(
    workspace.buffer().buffer(),
    workspace.offset(workspace_region::scratch) +
      vk::DeviceSize {scratch_offset},
    sizeof(std::uint32_t),
    0U);
  record_barrier(command_buffer, transfer_write_to_compute);
}

template<std::same_as<context> Context, std::invocable<std::uint32_t> MakePush>
void
record_chunks(
  vk::raii::CommandBuffer& command_buffer,
  const Context&           context,
  const compute_pipeline&  compute,
  std::uint32_t            count,
  std::uint32_t            tile_size,
  MakePush&&               make_push)
{
  if (count == 0) { return; }
  command_buffer.bindPipeline(
    vk::PipelineBindPoint::eCompute, *compute.pipeline());
  const auto stride = static_cast<std::uint32_t>(std::min(
    std::uint64_t {context.max_group_count()} * tile_size,
    std::uint64_t {count}));
  for (
    const auto first : std::views::indices(count) | std::views::stride(stride))
  {
    const auto first_element = static_cast<std::uint32_t>(first);
    const auto elements      = std::min(count - first_element, stride);
    push_compute<descriptor_table_backend::classic>(
      command_buffer, compute, make_push(first_element));
    dispatch(command_buffer, divide_rounding_up(elements, tile_size));
  }
}

static_assert(divide_rounding_up(0xFF'FF'FF'FFU, 256U) == 0x1'00'00'00U);

template<class Ports>
struct port_traits;

template<class... Ports>
struct port_traits<std::tuple<Ports...>>
{
  using elements = std::tuple<typename Ports::element_type...>;

  static constexpr std::array accesses {Ports::access...};
  static constexpr std::array sizes {Ports::size...};
};

template<fiat::scalar Element, class Stage>
using stage_ports = port_traits<typename Stage::template ports<Element>>;

using dispatch_words = std::array<
  std::uint32_t,
  fiat::skeleton_push_bytes / fiat::dispatch_push::word_bytes
>;

template<fiat::scalar Element, fiat::archetype_stage<Element> Stage>
using port_addresses =
  std::array<std::uint64_t, fiat::skeleton_push_of<Stage, Element>.ports>;

inline constexpr std::uint32_t grid_2d_group_count_y_limit {65'535U};

constexpr
auto
word_at(std::uint32_t offset) -> std::size_t
{ return offset / fiat::dispatch_push::word_bytes; }

template<fiat::scalar Argument>
constexpr
void
write_argument_words(
  std::span<std::uint32_t> destination,
  std::size_t&             word_offset,
  Argument                 value) noexcept
{
  if constexpr (sizeof(Argument) == sizeof(std::uint64_t))
  {
    const auto bits              = std::bit_cast<std::uint64_t>(value);
    destination[ word_offset++ ] = static_cast<std::uint32_t>(bits);
    destination[ word_offset++ ] = static_cast<std::uint32_t>(bits >> 32U);
  }
  else
  {
    destination[ word_offset++ ] = std::bit_cast<std::uint32_t>(value);
  }
}

template<fiat::scalar Element, fiat::archetype_stage<Element> Stage>
[[nodiscard]]
constexpr
auto
fill_dispatch_push(
  const Stage&                          stage,
  const port_addresses<Element, Stage>& addresses,
  std::uint32_t                         count) -> dispatch_words
{
  constexpr auto layout = fiat::skeleton_push_of<Stage, Element>;
  dispatch_words words {};
  for (const auto port_index : std::views::indices(layout.ports))
  {
    const auto address  = addresses[ port_index ];
    const auto word     = word_at(layout.address_offset(port_index));
    words[ word ]       = static_cast<std::uint32_t>(address);
    words[ word + 1UZ ] = static_cast<std::uint32_t>(address >> 32U);
  }
  words[ word_at(layout.count_offset()) ] = count;
  std::apply(
    [ & ]<class... Arguments>(const Arguments&... argument) -> void {
      if constexpr (sizeof...(Arguments) != 0UZ)
      {
        std::size_t word_offset {word_at(layout.argument_offset())};
        (write_argument_words(words, word_offset, argument), ...);
      }
    },
    stage.arguments);
  return words;
}

template<
  fiat::scalar                   Element,
  fiat::archetype_stage<Element> Stage,
  std::same_as<context>          Context
>
[[nodiscard]]
auto
record_kernel(
  vk::raii::CommandBuffer&              command_buffer,
  Context&                              context,
  const Stage&                          stage,
  const port_addresses<Element, Stage>& addresses,
  std::uint32_t                         count,
  std::optional<fiat::scan_method>      effective_scan = std::nullopt,
  std::uint32_t                         grid_width     = 0U,
  std::uint32_t                         grid_height    = 0U,
  std::uint32_t inner_size = 0U) -> std::expected<void, error_t>
{
  static_assert(
    (Stage::dispatches.size() == 1UZ &&
      Stage::dispatches.front().extent == fiat::dispatch_extent::per_element) ||
      (Stage::dispatches.size() == 1UZ &&
        Stage::dispatches.front().extent == fiat::dispatch_extent::grid_2d) ||
      std::ranges::all_of(
        Stage::dispatches,
        [](const fiat::dispatch_rule& rule) -> bool {
          return rule.extent == fiat::dispatch_extent::grid_stride &&
                 rule.maximum_groups == Stage::dispatches.front().maximum_groups;
        }),
    "record_kernel records one per_element dispatch, one 2D grid dispatch or "
    "grid_stride dispatches that share maximum_groups");

  constexpr auto layout = fiat::skeleton_push_of<Stage, Element>;
  constexpr auto rule   = Stage::dispatches.front();
  auto           words  = fill_dispatch_push<Element>(stage, addresses, count);
  const std::uint32_t tile_size = stage_tile_size<Stage>(context.group_size());
  if constexpr (rule.extent == fiat::dispatch_extent::grid_2d)
  {
    if constexpr (Stage::skeleton == fiat::skeleton_kind::contract)
    {
      if (grid_width == 0U || grid_height == 0U || inner_size == 0U)
      {
        return std::unexpected {
          make_app_error(app_error_code::invalid_data_size),
        };
      }
      words[ word_at(layout.argument_offset()) ] = inner_size;
    }
    else if (
      grid_width == 0U ||
      grid_height == 0U ||
      std::uint64_t {grid_width} * grid_height != count)
    {
      return std::unexpected {
        make_app_error(app_error_code::invalid_data_size),
      };
    }

    words[ word_at(layout.count_offset()) ] = grid_width;
    words[ word_at(layout.first_offset()) ] = grid_height;
    auto kernel = context.template kernel<Element, Stage>();
    if (!kernel) { return std::unexpected {kernel.error()}; }

    std::uint32_t tile_x {Stage::schedule.group_size};
    std::uint32_t tile_y {Stage::schedule.group_size_y};
    if constexpr (Stage::skeleton == fiat::skeleton_kind::contract)
    {
      if constexpr (std::same_as<typename Stage::input_type, fiat::float16>)
      {
        const auto tile = choose_cooperative_matrix_tile(
          context.device().selected_capabilities().compute);
        if (!tile)
        {
          return std::unexpected {
            make_app_error(app_error_code::feature_not_supported),
          };
        }

        tile_x = tile->columns;
        tile_y = tile->rows;
      }
      else
      {
        tile_x = fiat::contract_output_tile;
        tile_y = fiat::contract_output_tile;
      }
    }
    const std::uint32_t groups_x = divide_rounding_up(grid_width, tile_x);
    const std::uint32_t groups_y = divide_rounding_up(grid_height, tile_y);
    if (
      groups_x > context.max_group_count() ||
      groups_y > grid_2d_group_count_y_limit)
    {
      return std::unexpected {
        make_app_error(app_error_code::feature_not_supported),
      };
    }

    command_buffer.bindPipeline(
      vk::PipelineBindPoint::eCompute, *kernel->get().pipeline());
    push_compute<descriptor_table_backend::classic>(
      command_buffer, kernel->get(), words);
    dispatch(command_buffer, groups_x, groups_y);
    return {};
  }
  if constexpr (
    fiat::supports_chained_scan(Stage::skeleton) &&
    sizeof(Element) == sizeof(std::uint32_t))
  {
    const fiat::scan_method chosen = effective_scan.value_or(
      Stage::schedule.scan.value_or(fiat::scan_method::reduce_then_scan));
    if (chosen == fiat::scan_method::chained_scan)
    {
      auto kernel = context.template kernel<Element, Stage, 0UZ>(
        fiat::scan_method::chained_scan);
      if (!kernel) { return std::unexpected {kernel.error()}; }
      const std::uint32_t groups = std::min(
        divide_rounding_up(count, tile_size),
        std::min(fiat::detail::chained_group_limit, context.max_group_count()));
      command_buffer.bindPipeline(
        vk::PipelineBindPoint::eCompute, *kernel->get().pipeline());
      push_compute<descriptor_table_backend::classic>(
        command_buffer, kernel->get(), words);
      dispatch(command_buffer, groups);
      return {};
    }
  }
  if constexpr (rule.extent == fiat::dispatch_extent::grid_stride)
  {
    const auto kernels =
      [ & ]<std::size_t... Index>(std::index_sequence<Index...>) {
        return std::array {
          context.template kernel<Element, Stage, Index>(effective_scan)...,
        };
      }(std::make_index_sequence<Stage::dispatches.size()> {});
    if (
      const auto failed = std::ranges::find_if(
        kernels, [](const auto& kernel) -> bool { return !kernel; });
      failed != kernels.end())
    {
      return std::unexpected {failed->error()};
    }
    const std::uint32_t groups = std::min(
      divide_rounding_up(count, tile_size),
      std::min(rule.maximum_groups, context.max_group_count()));
    for (const auto index : std::views::indices(kernels.size()))
    {
      if (index != 0UZ) { record_barrier(command_buffer, compute_reuse); }
      const auto& kernel = kernels[ index ];
      command_buffer.bindPipeline(
        vk::PipelineBindPoint::eCompute, *kernel->get().pipeline());
      push_compute<descriptor_table_backend::classic>(
        command_buffer, kernel->get(), words);
      dispatch(command_buffer, groups);
    }
  }
  else
  {
    auto kernel = context.template kernel<Element, Stage>();
    if (!kernel) { return std::unexpected {kernel.error()}; }
    record_chunks(
      command_buffer,
      context,
      kernel->get(),
      count,
      tile_size,
      [ & ](std::uint32_t first) {
        words[ word_at(layout.first_offset()) ] = first;
        return words;
      });
  }
  return {};
}

template<
  fiat::scalar                   Element,
  fiat::archetype_stage<Element> Stage,
  std::same_as<context>          Context,
  fiat::scalar... PortElements
>
  requires std::same_as<
    std::tuple<PortElements...>,
    typename stage_ports<Element, Stage>::elements
  >
[[nodiscard]]
auto
record_kernel(
  vk::raii::CommandBuffer&         command_buffer,
  Context&                         context,
  const Stage&                     stage,
  const region_addresses<Stage>&   regions,
  std::optional<fiat::scan_method> effective_scan,
  const device_array<PortElements>&... ports) -> std::expected<void, error_t>
{
  static_assert(
    stage_ports<Element, Stage>::sizes.front() == 0U,
    "the first port of a stage sets the dispatch count");

  const std::array    sizes {ports.size()...};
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

  const std::array bound {
    ports.addressed_view(context.device())
      .transform([](const auto& view) -> std::uint64_t {
        return view.device_address();
      })...,
  };
  if (
    const auto failed = std::ranges::find_if(
      bound, [](const auto& address) -> bool { return !address.has_value(); });
    failed != bound.end())
  {
    return std::unexpected {failed->error()};
  }

  port_addresses<Element, Stage> addresses {};
  std::ranges::transform(
    bound, addresses.begin(), [](const auto& address) -> std::uint64_t {
      return *address;
    });
  std::ranges::copy(
    regions, std::span {addresses}.last(regions.size()).begin());

  return record_kernel<Element>(
    command_buffer, context, stage, addresses, count, effective_scan);
}

template<
  fiat::scalar                   Element,
  fiat::archetype_stage<Element> Stage,
  std::same_as<context>          Context,
  fiat::scalar... PortElements
>
  requires std::same_as<
    std::tuple<PortElements...>,
    typename stage_ports<Element, Stage>::elements
  >
[[nodiscard]]
auto
record_kernel(
  vk::raii::CommandBuffer&       command_buffer,
  Context&                       context,
  const Stage&                   stage,
  const region_addresses<Stage>& regions,
  const device_array<PortElements>&... ports) -> std::expected<void, error_t>
{
  return record_kernel<Element>(
    command_buffer, context, stage, regions, std::nullopt, ports...);
}

export
template<std::same_as<context> Context, class... Arguments>
[[nodiscard]]
auto
timed(Context& context, Arguments&&... arguments)
  -> std::expected<std::chrono::duration<double, std::nano>, error_t>
  requires requires(vk::raii::CommandBuffer& command_buffer) {
    {
      record(command_buffer, context, arguments...)
    } -> std::same_as<std::expected<void, error_t>>;
  }
{
  return submit_and_wait(
    context,
    [ & ](
      vk::raii::CommandBuffer& command_buffer) -> std::expected<void, error_t> {
      context.timestamps().reset_elapsed(command_buffer);
      context.timestamps().write(
        command_buffer, 0U, 0U, vk::PipelineStageFlagBits2::eTopOfPipe);
      if (auto error = record(command_buffer, context, arguments...); !error)
      {
        return error;
      }
      context.timestamps().write(
        command_buffer, 0U, 1U, vk::PipelineStageFlagBits2::eBottomOfPipe);
      return {};
    })
    .and_then(
      [ & ] -> std::expected<std::chrono::duration<double, std::nano>, error_t> {
        return context.timestamps().read_elapsed();
      });
}

export constexpr
auto
select_scan_method(
  const selected_device_capabilities& selected,
  std::uint32_t                       items = fiat::chained_scan_minimum_items,
  std::size_t element_bytes                 = sizeof(std::uint32_t)) noexcept
  -> fiat::scan_method
{
  if (
    element_bytes != sizeof(std::uint32_t) ||
    items < fiat::chained_scan_minimum_items)
  {
    return fiat::scan_method::reduce_then_scan;
  }
  return selected.scan_method == scan_method_preference::chained_scan
           ? fiat::scan_method::chained_scan
           : fiat::scan_method::reduce_then_scan;
}

export constexpr
auto
resolve_scan_selection(
  const selected_device_capabilities& selected,
  std::optional<fiat::scan_method>    requested,
  bool                                in_place,
  std::uint32_t                       items = fiat::chained_scan_minimum_items,
  std::size_t element_bytes                 = sizeof(std::uint32_t)) noexcept
  -> std::expected<fiat::scan_method, error_t>
{
  if (
    requested == fiat::scan_method::chained_scan &&
    (in_place || element_bytes != sizeof(std::uint32_t)))
  {
    return std::unexpected {
      make_app_error(app_error_code::unsupported_operation),
    };
  }
  if (requested.has_value()) { return *requested; }
  if (in_place || element_bytes != sizeof(std::uint32_t))
  {
    return fiat::scan_method::reduce_then_scan;
  }
  return select_scan_method(selected, items, element_bytes);
}

export constexpr
auto
select_compact_method(
  const selected_device_capabilities& selected,
  std::uint32_t items = fiat::chained_scan_minimum_items) noexcept
  -> fiat::compact_method
{
  if (items < fiat::chained_scan_minimum_items)
  {
    return fiat::compact_method::fallback_chain;
  }
  return selected.compact_method == compact_method_preference::fused_single_pass
           ? fiat::compact_method::fused_single_pass
           : fiat::compact_method::fallback_chain;
}

export constexpr
auto
resolve_compact_selection(
  const selected_device_capabilities& selected,
  std::optional<fiat::compact_method> requested,
  bool                                in_place,
  std::uint32_t items = fiat::chained_scan_minimum_items) noexcept
  -> std::expected<fiat::compact_method, error_t>
{
  if (requested == fiat::compact_method::fused_single_pass && in_place)
  {
    return std::unexpected {
      make_app_error(app_error_code::unsupported_operation),
    };
  }
  if (requested.has_value()) { return *requested; }
  if (in_place) { return fiat::compact_method::fallback_chain; }
  return select_compact_method(selected, items);
}

} // namespace vkpp::gpu
