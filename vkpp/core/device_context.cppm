export module vkpp.device;

import std;
import vulkan;

import vkpp.instance;
import vkpp.memory.vma;
import vkpp.error;
import vkpp.capabilities;
import vkpp.diagnostics;

namespace vkpp
{

using namespace std::string_view_literals;

export struct feature_tag
{
  struct sampler_anisotropy {};
  struct sample_rate_shading {};
  struct dynamic_rendering {};
  struct synchronization2 {};
  struct extended_dynamic_state {};
  struct timeline_semaphore {};
  struct host_query_reset {};
  struct descriptor_indexing {};
  struct buffer_device_address {};
  struct graphics_pipeline_library {};
  struct shader_object {};
  struct descriptor_heap {};
  struct pipeline_binary {};
  struct maintenance4 {};
  struct vulkan_memory_model {};
  struct zero_initialize_workgroup_memory {};
  struct subgroup_size_control {};
  struct subgroup_extended_types {};
  struct subgroup_uniform_control_flow {};
  struct maximal_reconvergence {};
  struct subgroup_partitioned {};
  struct cooperative_matrix {};
  struct integer_dot_product {};
  struct int64_atomics {};
  struct float_atomics {};
  struct workgroup_memory_explicit_layout {};
  struct float64 {};
  struct float16 {};
  struct storage_buffer_16_bit_access {};
};

export template<typename Tag>
struct feature_traits;

template<>
struct feature_traits<feature_tag::sampler_anisotropy>
{
  static constexpr auto member = &device_feature_requests::sampler_anisotropy;
};

template<>
struct feature_traits<feature_tag::sample_rate_shading>
{
  static constexpr auto member = &device_feature_requests::sample_rate_shading;
};

template<>
struct feature_traits<feature_tag::dynamic_rendering>
{
  static constexpr auto member = &device_feature_requests::dynamic_rendering;
};

template<>
struct feature_traits<feature_tag::synchronization2>
{
  static constexpr auto member = &device_feature_requests::synchronization2;
};

template<>
struct feature_traits<feature_tag::extended_dynamic_state>
{
  static constexpr auto member =
    &device_feature_requests::extended_dynamic_state;
};

template<>
struct feature_traits<feature_tag::timeline_semaphore>
{
  static constexpr auto member = &device_feature_requests::timeline_semaphore;
};

template<>
struct feature_traits<feature_tag::host_query_reset>
{
  static constexpr auto member = &device_feature_requests::host_query_reset;
};

template<>
struct feature_traits<feature_tag::descriptor_indexing>
{
  static constexpr auto member = &device_feature_requests::descriptor_indexing;
};

template<>
struct feature_traits<feature_tag::buffer_device_address>
{
  static constexpr auto member =
    &device_feature_requests::buffer_device_address;
};

template<>
struct feature_traits<feature_tag::graphics_pipeline_library>
{
  static constexpr auto member =
    &device_feature_requests::graphics_pipeline_library;
};

template<>
struct feature_traits<feature_tag::shader_object>
{
  static constexpr auto member = &device_feature_requests::shader_object;
};

template<>
struct feature_traits<feature_tag::descriptor_heap>
{
  static constexpr std::array extensions {
    vk::EXTDescriptorIndexingExtensionName,
  };
  static constexpr auto prerequisite_member =
    &device_feature_requests::buffer_device_address;
};

template<>
struct feature_traits<feature_tag::pipeline_binary>
{
  static constexpr std::array extensions {
    vk::KHRPipelineBinaryExtensionName,
  };
};

template<>
struct feature_traits<feature_tag::maintenance4>
{
  static constexpr auto member = &device_feature_requests::maintenance4;
};

template<>
struct feature_traits<feature_tag::vulkan_memory_model>
{
  static constexpr auto member = &device_feature_requests::vulkan_memory_model;
};

template<>
struct feature_traits<feature_tag::zero_initialize_workgroup_memory>
{
  static constexpr auto member =
    &device_feature_requests::zero_initialize_workgroup_memory;
};

template<>
struct feature_traits<feature_tag::subgroup_size_control>
{
  static constexpr auto member =
    &device_feature_requests::subgroup_size_control;
};

template<>
struct feature_traits<feature_tag::subgroup_extended_types>
{
  static constexpr auto member =
    &device_feature_requests::subgroup_extended_types;
};

template<>
struct feature_traits<feature_tag::subgroup_uniform_control_flow>
{
  static constexpr auto member =
    &device_feature_requests::subgroup_uniform_control_flow;
  static constexpr std::array extensions {
    vk::KHRShaderSubgroupUniformControlFlowExtensionName,
  };
};

template<>
struct feature_traits<feature_tag::maximal_reconvergence>
{
  static constexpr auto member =
    &device_feature_requests::maximal_reconvergence;
  static constexpr std::array extensions {
    vk::KHRShaderMaximalReconvergenceExtensionName,
  };
};

template<>
struct feature_traits<feature_tag::subgroup_partitioned>
{
  static constexpr auto member = &device_feature_requests::subgroup_partitioned;
  static constexpr std::array extensions {
    vk::EXTShaderSubgroupPartitionedExtensionName,
  };
};

template<>
struct feature_traits<feature_tag::cooperative_matrix>
{
  static constexpr auto member = &device_feature_requests::cooperative_matrix;
  static constexpr std::array extensions {
    vk::KHRCooperativeMatrixExtensionName,
  };
};

template<>
struct feature_traits<feature_tag::integer_dot_product>
{
  static constexpr auto member = &device_feature_requests::integer_dot_product;
};

template<>
struct feature_traits<feature_tag::int64_atomics>
{
  static constexpr auto member = &device_feature_requests::int64_atomics;
};

template<>
struct feature_traits<feature_tag::float_atomics>
{
  static constexpr auto       member = &device_feature_requests::float_atomics;
  static constexpr std::array extensions {
    vk::EXTShaderAtomicFloatExtensionName,
    vk::EXTShaderAtomicFloat2ExtensionName,
  };
};

template<>
struct feature_traits<feature_tag::workgroup_memory_explicit_layout>
{
  static constexpr auto member =
    &device_feature_requests::workgroup_memory_explicit_layout;
  static constexpr std::array extensions {
    vk::KHRWorkgroupMemoryExplicitLayoutExtensionName,
  };
};

template<>
struct feature_traits<feature_tag::float64>
{
  static constexpr auto member = &device_feature_requests::float64;
};

template<>
struct feature_traits<feature_tag::float16>
{
  static constexpr auto member = &device_feature_requests::float16;
};

template<>
struct feature_traits<feature_tag::storage_buffer_16_bit_access>
{
  static constexpr auto member =
    &device_feature_requests::storage_buffer_16_bit_access;
};

export [[nodiscard]]
auto
score_physical_device(
  const vk::raii::PhysicalDevice& physical_device,
  physical_device_rank_policy     policy = {}) -> std::int64_t
{
  const auto   properties = physical_device.getProperties();
  const auto   memory     = physical_device.getMemoryProperties();
  std::int64_t device_local_bytes {};
  for (auto index : std::views::indices(memory.memoryHeapCount))
  {
    if (memory.memoryHeaps[ index ].flags & vk::MemoryHeapFlagBits::eDeviceLocal)
    {
      device_local_bytes +=
        static_cast<std::int64_t>(memory.memoryHeaps[ index ].size);
    }
  }
  std::int64_t tier {};
  if (policy.prefer_discrete)
  {
    switch (properties.deviceType)
    {
    case vk::PhysicalDeviceType::eDiscreteGpu :
    {
      tier = 3LL;
      break;
    }
    case vk::PhysicalDeviceType::eIntegratedGpu :
    {
      tier = 2LL;
      break;
    }
    case vk::PhysicalDeviceType::eVirtualGpu :
    {
      tier = 1LL;
      break;
    }
    default :
    {
      tier = 0LL;
      break;
    }
    }
  }
  return (tier << 56) + device_local_bytes;
}

export class device_extensions
{
  using name_set = std::flat_set<std::string, std::less<>>;

public:
  [[nodiscard]]
  static
  auto
  query(const vk::raii::PhysicalDevice& physical_device) -> device_extensions
  {
    device_extensions output {};
    output.names_ =
      physical_device.enumerateDeviceExtensionProperties()
        .transform(
          [](std::span<const vk::ExtensionProperties> available) -> name_set {
            return name_set {
              std::from_range,
              available |
                std::views::transform(
                  [](const vk::ExtensionProperties& properties) -> std::string {
                    return std::string {
                      std::string_view {properties.extensionName},
                    };
                  }),
            };
          })
        .value_or(name_set {});
    return output;
  }

  [[nodiscard]]
  auto
  contains(std::string_view name) const -> bool
  { return names_.contains(name); }

  [[nodiscard]]
  auto
  contains_all(std::span<const char* const> names) const -> bool
  {
    return std::ranges::all_of(names, [ this ](std::string_view name) -> bool {
      return contains(name);
    });
  }

private:
  name_set names_ {};
};

export [[nodiscard]]
auto
descriptor_heap_supported(
  const vk::raii::PhysicalDevice& physical_device,
  const device_extensions&        extensions) -> bool
{
  if (!extensions.contains(vk::EXTDescriptorHeapExtensionName))
  {
    return false;
  }

  const auto features = physical_device.getFeatures2<
    vk::PhysicalDeviceFeatures2,
    vk::PhysicalDeviceDescriptorHeapFeaturesEXT
  >();
  return features.get<vk::PhysicalDeviceDescriptorHeapFeaturesEXT>()
           .descriptorHeap == vk::True;
}

export class device_context
{
public:
  [[nodiscard]]
  static
  auto
  create(
    const instance_context&           instance,
    const device_requirements&        requirements,
    std::optional<diagnostic_buffer&> diagnostics = {})
    -> std::expected<device_context, error_t>
  {
    if (requirements.profiles.empty())
    {
      return std::unexpected {
        make_app_error(app_error_code::missing_required_argument),
      };
    }

    return map_vk_error(
      instance.instance().enumeratePhysicalDevices(), diagnostics)
      .and_then(
        [ & ](std::vector<vk::raii::PhysicalDevice>&& devices)
          -> std::expected<device_context, error_t> {
          const auto surface_ref =
            requirements.require_present
              ? std::optional {std::cref(instance.surface())}
              : std::nullopt;

          // clang-format off
          const auto available_extensions =
            devices
            | std::views::transform(&device_extensions::query)
            | std::ranges::to<std::vector>();
          // clang-format on

          for (
            auto profile_index :
            std::views::indices(requirements.profiles.size()))
          {
            const auto& profile = requirements.profiles[ profile_index ];
            auto        candidates =
              std::views::zip(devices, available_extensions) |
              std::views::filter([ & ](const auto& candidate) -> bool {
                const auto& [ physical, physical_extensions ] = candidate;
                if (requirements.require_present)
                {
                  if (!surface_ref.has_value()) { return false; }
                  if (!find_graphics_present_qf(physical, surface_ref->get())
                        .has_value())
                  {
                    return false;
                  }
                }
                return profile_is_viable(
                  physical,
                  physical_extensions,
                  profile,
                  requirements,
                  diagnostics);
              });
            auto chosen = std::ranges::max_element(
              candidates,
              std::less {},
              [ & ](const auto& candidate) -> std::int64_t {
                return score_physical_device(
                  std::get<0>(candidate), requirements.rank);
              });
            if (chosen == candidates.end()) { continue; }

            device_context output {};
            output.physical_device_ = std::move(std::get<0>(*chosen));

            const auto binary_props =
              output.physical_device_
                .getProperties2<
                  vk::PhysicalDeviceProperties2,
                  vk::PhysicalDevicePipelineBinaryPropertiesKHR
                >()
                .get<vk::PhysicalDevicePipelineBinaryPropertiesKHR>();

            const auto compute_support = query_compute_capabilities(
              output.physical_device_, std::get<1>(*chosen));
            auto enabled = resolve_enabled_features(
              profile, output.physical_device_, compute_support, diagnostics);
            const auto compute =
              restrict_compute_capabilities(compute_support, enabled);
            const auto mode =
              resolve_pipeline_mode(profile.pipeline, binary_props);
            const auto backend =
              profile.descriptor == descriptor_binding_request::heap
                ? descriptor_table_backend::heap
                : descriptor_table_backend::classic;

            const auto extensions = derive_device_extensions(
              enabled, compute, requirements.extra_extensions);
            auto feature_chain = make_enable_chain(enabled, compute);
            unlink_disabled_features(feature_chain, enabled, compute);

            vk::DevicePipelineBinaryInternalCacheControlKHR cache_control {};
            const void*                                     p_next =
              &feature_chain.get<vk::PhysicalDeviceFeatures2>();
            if (
              mode == pipeline_persistence_mode::application_binary &&
              binary_props.pipelineBinaryInternalCacheControl == vk::True)
            {
              cache_control.pNext                = p_next;
              cache_control.disableInternalCache = vk::True;
              p_next                             = &cache_control;
            }

            output.graphics_qf_index_ =
              requirements.require_present
                ? *find_graphics_present_qf(
                    output.physical_device_, instance.surface())
                : *find_graphics_qf(output.physical_device_);

            const float                              queue_priority {0.5F};
            std::array<vk::DeviceQueueCreateInfo, 2> queue_create_infos {};
            std::uint32_t queue_create_info_count {1U};
            queue_create_infos[ 0 ] = vk::DeviceQueueCreateInfo {
              .queueFamilyIndex = output.graphics_qf_index_,
              .queueCount       = 1U,
              .pQueuePriorities = &queue_priority,
            };
            output.transfer_qf_index_ = output.graphics_qf_index_;
            if (requirements.request_dedicated_transfer)
            {
              if (
                const auto transfer_qf =
                  find_dedicated_transfer_qf(output.physical_device_))
              {
                output.transfer_qf_index_ = *transfer_qf;
                queue_create_infos[ 1 ]   = vk::DeviceQueueCreateInfo {
                  .queueFamilyIndex = *transfer_qf,
                  .queueCount       = 1,
                  .pQueuePriorities = &queue_priority,
                };
                queue_create_info_count = 2U;
              }
            }
            output.min_uniform_buffer_offset_alignment_ =
              output.physical_device_.getProperties()
                .limits.minUniformBufferOffsetAlignment;

            const vk::DeviceCreateInfo device_create_info {
              .pNext                = p_next,
              .queueCreateInfoCount = queue_create_info_count,
              .pQueueCreateInfos    = queue_create_infos.data(),
              .enabledExtensionCount =
                static_cast<std::uint32_t>(extensions.size()),
              .ppEnabledExtensionNames = extensions.data(),
            };

            return map_vk_error(
              output.physical_device_.createDevice(device_create_info),
              diagnostics)
              .transform([ & ](vk::raii::Device&& device) -> void {
                output.device_ = std::move(device);
                output.graphics_queue_ =
                  output.device_.getQueue(output.graphics_qf_index_, 0);
                output.transfer_queue_ =
                  output.device_.getQueue(output.transfer_qf_index_, 0);
                output.msaa_samples_ =
                  get_max_usable_msaa_count(output.physical_device_);
              })
              .and_then([ & ] -> std::expected<void, error_t> {
                return vma_policy::create(
                  *instance.instance(),
                  output.physical_device_,
                  output.device_,
                  requirements.min_api_version,
                  enabled.buffer_device_address || enabled.descriptor_heap)
                  .transform([ & ](vma_policy&& policy) -> void {
                    output.allocator_ = std::move(policy);
                  });
              })
              .transform([ & ] -> device_context {
                output.selected_ = selected_device_capabilities {
                  .profile_name   = std::string {profile.name},
                  .profile_index  = static_cast<std::uint32_t>(profile_index),
                  .descriptor     = backend,
                  .pipeline       = mode,
                  .scan_method    = profile.scan_method,
                  .compact_method = profile.compact_method,
                  .chained_scan_spin_limit    = profile.chained_scan_spin_limit,
                  .enabled                    = enabled,
                  .pipeline_binary_properties = binary_props,
                  .descriptor_heap_enabled    = enabled.descriptor_heap,
                  .pipeline_binary_enabled    = enabled.pipeline_binary,
                  .compute                    = compute,
                };
                return std::move(output);
              });
          }

          return std::unexpected {
            make_app_error(app_error_code::no_suitable_gpu),
          };
        });
  }

  [[nodiscard]]
  auto
  physical_device(this auto&& self) -> decltype(auto)
  { return std::forward_like<decltype(self)>(self.physical_device_); }

  [[nodiscard]]
  auto
  device(this auto&& self) -> decltype(auto)
  { return std::forward_like<decltype(self)>(self.device_); }

  [[nodiscard]]
  auto
  graphics_queue(this auto&& self) -> decltype(auto)
  { return std::forward_like<decltype(self)>(self.graphics_queue_); }

  [[nodiscard]]
  auto
  transfer_queue(this auto&& self) -> decltype(auto)
  { return std::forward_like<decltype(self)>(self.transfer_queue_); }

  [[nodiscard]]
  auto
  allocator(this auto&& self) -> decltype(auto)
  { return std::forward_like<decltype(self)>(self.allocator_); }

  [[nodiscard]]
  auto
  graphics_qf_index(this auto&& self) -> decltype(auto)
  { return std::forward_like<decltype(self)>(self.graphics_qf_index_); }

  [[nodiscard]]
  auto
  transfer_qf_index(this auto&& self) -> decltype(auto)
  { return std::forward_like<decltype(self)>(self.transfer_qf_index_); }

  [[nodiscard]]
  auto
  msaa_samples(this auto&& self) -> decltype(auto)
  { return std::forward_like<decltype(self)>(self.msaa_samples_); }

  [[nodiscard]]
  auto
  graphics_pipeline_library_fast_linking() const -> bool
  { return graphics_pipeline_library_fast_linking_; }

  [[nodiscard]]
  auto
  min_uniform_buffer_offset_alignment(this auto&& self) -> decltype(auto)
  {
    return std::forward_like<decltype(self)>(
      self.min_uniform_buffer_offset_alignment_);
  }

  [[nodiscard]]
  auto
  selected_capabilities() const -> const selected_device_capabilities&
  { return selected_; }

  [[nodiscard]]
  auto
  has_dedicated_transfer() const -> bool
  { return transfer_qf_index_ != graphics_qf_index_; }

private:
  using device_feature_chain = vk::StructureChain<
    vk::PhysicalDeviceFeatures2,
    vk::PhysicalDeviceVulkan11Features,
    vk::PhysicalDeviceVulkan12Features,
    vk::PhysicalDeviceVulkan13Features,
    vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT,
    vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT,
    vk::PhysicalDeviceShaderObjectFeaturesEXT,
    vk::PhysicalDeviceDescriptorHeapFeaturesEXT,
    vk::PhysicalDevicePipelineBinaryFeaturesKHR,
    vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR,
    vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR,
    vk::PhysicalDeviceShaderSubgroupPartitionedFeaturesEXT,
    vk::PhysicalDeviceCooperativeMatrixFeaturesKHR,
    vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT,
    vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT,
    vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR,
    vk::PhysicalDeviceMaintenance9FeaturesKHR
  >;

  [[nodiscard]]
  static constexpr
  auto
  make_enable_chain(
    const enabled_device_features& enabled, const compute_capabilities& compute)
    -> device_feature_chain
  {
    device_feature_chain chain {};
    const bool           device_address =
      enabled.buffer_device_address || enabled.descriptor_heap;

    auto& core             = chain.get<vk::PhysicalDeviceFeatures2>().features;
    core.samplerAnisotropy = vk::Bool32 {enabled.sampler_anisotropy};
    core.sampleRateShading = vk::Bool32 {enabled.sample_rate_shading};
    core.shaderInt64       = vk::Bool32 {device_address};
    core.shaderFloat64     = vk::Bool32 {enabled.float64};

    chain.get<vk::PhysicalDeviceVulkan11Features>().storageBuffer16BitAccess =
      vk::Bool32 {enabled.storage_buffer_16_bit_access};

    auto& v12              = chain.get<vk::PhysicalDeviceVulkan12Features>();
    v12.shaderFloat16      = vk::Bool32 {enabled.float16};
    v12.timelineSemaphore  = vk::Bool32 {enabled.timeline_semaphore};
    v12.hostQueryReset     = vk::Bool32 {enabled.host_query_reset};
    v12.descriptorIndexing = vk::Bool32 {enabled.descriptor_indexing};
    v12.shaderSampledImageArrayNonUniformIndexing =
      vk::Bool32 {enabled.descriptor_indexing};
    v12.runtimeDescriptorArray = vk::Bool32 {enabled.descriptor_indexing};
    v12.descriptorBindingPartiallyBound =
      vk::Bool32 {enabled.descriptor_indexing};
    v12.descriptorBindingSampledImageUpdateAfterBind =
      vk::Bool32 {enabled.descriptor_indexing};
    v12.descriptorBindingUpdateUnusedWhilePending =
      vk::Bool32 {enabled.descriptor_indexing};
    v12.descriptorBindingVariableDescriptorCount =
      vk::Bool32 {enabled.descriptor_indexing};
    v12.bufferDeviceAddress          = vk::Bool32 {device_address};
    v12.vulkanMemoryModel            = vk::Bool32 {enabled.vulkan_memory_model};
    v12.vulkanMemoryModelDeviceScope = vk::Bool32 {enabled.vulkan_memory_model};
    v12.shaderSubgroupExtendedTypes =
      vk::Bool32 {compute.subgroup_extended_types};
    v12.shaderBufferInt64Atomics = vk::Bool32 {compute.buffer_int64_atomics};
    v12.shaderSharedInt64Atomics = vk::Bool32 {compute.shared_int64_atomics};

    auto& v13                = chain.get<vk::PhysicalDeviceVulkan13Features>();
    v13.dynamicRendering     = vk::Bool32 {enabled.dynamic_rendering};
    v13.synchronization2     = vk::Bool32 {enabled.synchronization2};
    v13.maintenance4         = vk::Bool32 {enabled.maintenance4};
    v13.subgroupSizeControl  = vk::Bool32 {compute.subgroup_size_control};
    v13.computeFullSubgroups = vk::Bool32 {compute.compute_full_subgroups};
    v13.shaderIntegerDotProduct = vk::Bool32 {compute.integer_dot_product};
    v13.shaderZeroInitializeWorkgroupMemory =
      vk::Bool32 {enabled.zero_initialize_workgroup_memory};

    chain.get<vk::PhysicalDeviceMaintenance9FeaturesKHR>().maintenance9 =
      vk::Bool32 {enabled.maintenance9};

    auto& eds = chain.get<vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT>();
    eds.extendedDynamicState = vk::Bool32 {enabled.extended_dynamic_state};

    chain.get<vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT>()
      .graphicsPipelineLibrary = vk::Bool32 {enabled.graphics_pipeline_library};

    chain.get<vk::PhysicalDeviceShaderObjectFeaturesEXT>().shaderObject =
      vk::Bool32 {enabled.shader_object};

    chain.get<vk::PhysicalDeviceDescriptorHeapFeaturesEXT>().descriptorHeap =
      vk::Bool32 {enabled.descriptor_heap};

    chain.get<vk::PhysicalDevicePipelineBinaryFeaturesKHR>().pipelineBinaries =
      vk::Bool32 {enabled.pipeline_binary};

    chain.get<vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR>()
      .shaderSubgroupUniformControlFlow =
      vk::Bool32 {compute.subgroup_uniform_control_flow};

    chain.get<vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR>()
      .shaderMaximalReconvergence = vk::Bool32 {compute.maximal_reconvergence};

    chain.get<vk::PhysicalDeviceShaderSubgroupPartitionedFeaturesEXT>()
      .shaderSubgroupPartitioned = vk::Bool32 {compute.subgroup_partitioned};

    chain.get<vk::PhysicalDeviceCooperativeMatrixFeaturesKHR>()
      .cooperativeMatrix = vk::Bool32 {compute.cooperative_matrix};

    auto& float_atomics =
      chain.get<vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT>();
    float_atomics.shaderBufferFloat32AtomicAdd =
      vk::Bool32 {compute.buffer_float32_atomic_add};
    float_atomics.shaderSharedFloat32AtomicAdd =
      vk::Bool32 {compute.shared_float32_atomic_add};

    auto& float_minimum_maximum =
      chain.get<vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT>();
    float_minimum_maximum.shaderBufferFloat32AtomicMinMax =
      vk::Bool32 {compute.buffer_float32_atomic_minimum_maximum};
    float_minimum_maximum.shaderSharedFloat32AtomicMinMax =
      vk::Bool32 {compute.shared_float32_atomic_minimum_maximum};

    chain.get<vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR>()
      .workgroupMemoryExplicitLayout =
      vk::Bool32 {compute.workgroup_memory_explicit_layout};

    return chain;
  }

  static
  void
  unlink_disabled_features(
    device_feature_chain&          chain,
    const enabled_device_features& enabled,
    const compute_capabilities&    compute)
  {
    if (!enabled.extended_dynamic_state)
    {
      chain.unlink<vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT>();
    }
    if (!enabled.graphics_pipeline_library)
    {
      chain.unlink<vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT>();
    }
    if (!enabled.shader_object)
    {
      chain.unlink<vk::PhysicalDeviceShaderObjectFeaturesEXT>();
    }
    if (!enabled.descriptor_heap)
    {
      chain.unlink<vk::PhysicalDeviceDescriptorHeapFeaturesEXT>();
    }
    if (!enabled.pipeline_binary)
    {
      chain.unlink<vk::PhysicalDevicePipelineBinaryFeaturesKHR>();
    }
    if (!compute.subgroup_uniform_control_flow)
    {
      using uniform_control_flow =
        vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR;
      chain.unlink<uniform_control_flow>();
    }
    if (!compute.maximal_reconvergence)
    {
      chain.unlink<vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR>();
    }
    if (!compute.subgroup_partitioned)
    {
      chain.unlink<vk::PhysicalDeviceShaderSubgroupPartitionedFeaturesEXT>();
    }
    if (!compute.cooperative_matrix)
    {
      chain.unlink<vk::PhysicalDeviceCooperativeMatrixFeaturesKHR>();
    }
    if (!any_float_atomics(compute))
    {
      chain.unlink<vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT>();
    }
    if (!any_float_minimum_maximum(compute))
    {
      chain.unlink<vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT>();
    }
    if (!compute.workgroup_memory_explicit_layout)
    {
      using explicit_layout =
        vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR;
      chain.unlink<explicit_layout>();
    }
    if (!enabled.maintenance9)
    {
      chain.unlink<vk::PhysicalDeviceMaintenance9FeaturesKHR>();
    }
  }

  [[nodiscard]]
  static constexpr
  auto
  any_int64_atomics(const compute_capabilities& compute) -> bool
  { return compute.buffer_int64_atomics || compute.shared_int64_atomics; }

  [[nodiscard]]
  static constexpr
  auto
  any_float_minimum_maximum(const compute_capabilities& compute) -> bool
  {
    return compute.buffer_float32_atomic_minimum_maximum ||
           compute.shared_float32_atomic_minimum_maximum;
  }

  [[nodiscard]]
  static constexpr
  auto
  any_float_atomics(const compute_capabilities& compute) -> bool
  {
    return compute.buffer_float32_atomic_add ||
           compute.shared_float32_atomic_add ||
           any_float_minimum_maximum(compute);
  }

  template<class Feature>
  [[nodiscard]]
  static
  auto
  query_extension_feature(
    const vk::raii::PhysicalDevice& physical_device,
    const device_extensions&        extensions,
    std::string_view                extension_name) -> Feature
  {
    if (!extensions.contains(extension_name)) { return Feature {}; }
    auto feature =
      physical_device.getFeatures2<vk::PhysicalDeviceFeatures2, Feature>()
        .template get<Feature>();
    feature.pNext = nullptr;
    return feature;
  }

  [[nodiscard]]
  static
  auto
  query_compute_capabilities(
    const vk::raii::PhysicalDevice& physical_device,
    const device_extensions&        extensions) -> compute_capabilities
  {
    const auto properties = physical_device.getProperties2<
      vk::PhysicalDeviceProperties2,
      vk::PhysicalDeviceVulkan11Properties,
      vk::PhysicalDeviceVulkan13Properties
    >();
    const auto& limits =
      properties.get<vk::PhysicalDeviceProperties2>().properties.limits;
    const auto& vulkan11 =
      properties.get<vk::PhysicalDeviceVulkan11Properties>();
    const auto& vulkan13 =
      properties.get<vk::PhysicalDeviceVulkan13Properties>();

    const auto features = physical_device.getFeatures2<
      vk::PhysicalDeviceFeatures2,
      vk::PhysicalDeviceVulkan11Features,
      vk::PhysicalDeviceVulkan12Features,
      vk::PhysicalDeviceVulkan13Features
    >();
    const auto& vulkan11_features =
      features.get<vk::PhysicalDeviceVulkan11Features>();
    const auto& vulkan12_features =
      features.get<vk::PhysicalDeviceVulkan12Features>();
    const auto& vulkan13_features =
      features.get<vk::PhysicalDeviceVulkan13Features>();
    const auto& core_features =
      features.get<vk::PhysicalDeviceFeatures2>().features;

    const auto uniform_control_flow = query_extension_feature<
      vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR
    >(physical_device,
      extensions,
      vk::KHRShaderSubgroupUniformControlFlowExtensionName);
    const auto maximal_reconvergence = query_extension_feature<
      vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR
    >(physical_device,
      extensions,
      vk::KHRShaderMaximalReconvergenceExtensionName);
    const auto partitioned = query_extension_feature<
      vk::PhysicalDeviceShaderSubgroupPartitionedFeaturesEXT
    >(physical_device,
      extensions,
      vk::EXTShaderSubgroupPartitionedExtensionName);
    const auto cooperative_matrix = query_extension_feature<
      vk::PhysicalDeviceCooperativeMatrixFeaturesKHR
    >(physical_device, extensions, vk::KHRCooperativeMatrixExtensionName);
    const auto float_atomics = query_extension_feature<
      vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT
    >(physical_device, extensions, vk::EXTShaderAtomicFloatExtensionName);
    const auto float_minimum_maximum = query_extension_feature<
      vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT
    >(physical_device, extensions, vk::EXTShaderAtomicFloat2ExtensionName);
    const auto explicit_layout = query_extension_feature<
      vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR
    >(physical_device,
      extensions,
      vk::KHRWorkgroupMemoryExplicitLayoutExtensionName);

    const auto maintenance9_feature = query_extension_feature<
      vk::PhysicalDeviceMaintenance9FeaturesKHR
    >(physical_device, extensions, vk::KHRMaintenance9ExtensionName);

    const auto queue_families = physical_device.getQueueFamilyProperties();
    const auto it             = std::ranges::find_if(
      queue_families, [](const vk::QueueFamilyProperties& qf) {
        return static_cast<bool>(qf.queueFlags & vk::QueueFlagBits::eGraphics);
      });
    const std::uint32_t timestamp_valid_bits =
      it != queue_families.end() ? it->timestampValidBits : 0U;

    compute_capabilities output {
      .subgroup_size                 = vulkan11.subgroupSize,
      .minimum_subgroup_size         = vulkan13.minSubgroupSize,
      .maximum_subgroup_size         = vulkan13.maxSubgroupSize,
      .maximum_workgroup_subgroups   = vulkan13.maxComputeWorkgroupSubgroups,
      .subgroup_stages               = vulkan11.subgroupSupportedStages,
      .subgroup_operations           = vulkan11.subgroupSupportedOperations,
      .required_subgroup_size_stages = vulkan13.requiredSubgroupSizeStages,
      .subgroup_size_control = vulkan13_features.subgroupSizeControl == vk::True,
      .compute_full_subgroups =
        vulkan13_features.computeFullSubgroups == vk::True,
      .subgroup_extended_types =
        vulkan12_features.shaderSubgroupExtendedTypes == vk::True,
      .subgroup_uniform_control_flow =
        uniform_control_flow.shaderSubgroupUniformControlFlow == vk::True,
      .maximal_reconvergence =
        maximal_reconvergence.shaderMaximalReconvergence == vk::True,
      .subgroup_partitioned = partitioned.shaderSubgroupPartitioned == vk::True,
      .cooperative_matrix   = cooperative_matrix.cooperativeMatrix == vk::True,
      .integer_dot_product =
        vulkan13_features.shaderIntegerDotProduct == vk::True,
      .buffer_int64_atomics =
        vulkan12_features.shaderBufferInt64Atomics == vk::True,
      .shared_int64_atomics =
        vulkan12_features.shaderSharedInt64Atomics == vk::True,
      .buffer_float32_atomic_add =
        float_atomics.shaderBufferFloat32AtomicAdd == vk::True,
      .shared_float32_atomic_add =
        float_atomics.shaderSharedFloat32AtomicAdd == vk::True,
      .buffer_float32_atomic_minimum_maximum =
        float_minimum_maximum.shaderBufferFloat32AtomicMinMax == vk::True,
      .shared_float32_atomic_minimum_maximum =
        float_minimum_maximum.shaderSharedFloat32AtomicMinMax == vk::True,
      .shader_int64   = core_features.shaderInt64 == vk::True,
      .shader_float64 = core_features.shaderFloat64 == vk::True,
      .shader_float16 = vulkan12_features.shaderFloat16 == vk::True,
      .storage_buffer_16_bit_access =
        vulkan11_features.storageBuffer16BitAccess == vk::True,
      .workgroup_memory_explicit_layout =
        explicit_layout.workgroupMemoryExplicitLayout == vk::True,
      .maximum_shared_memory_size  = limits.maxComputeSharedMemorySize,
      .maximum_push_constants_size = limits.maxPushConstantsSize,
      .maximum_buffer_size         = vulkan13.maxBufferSize,
      .maximum_workgroup_size =
        {
          limits.maxComputeWorkGroupSize[ 0 ],
          limits.maxComputeWorkGroupSize[ 1 ],
          limits.maxComputeWorkGroupSize[ 2 ],
        },
      .maximum_workgroup_invocations = limits.maxComputeWorkGroupInvocations,
      .timestamp_period              = limits.timestampPeriod,
      .timestamp_valid_bits          = timestamp_valid_bits,
      .maintenance9 = maintenance9_feature.maintenance9 == vk::True,
    };
    if (output.cooperative_matrix)
    {
      output.cooperative_matrix_properties =
        physical_device.getCooperativeMatrixPropertiesKHR().value_or(
          std::vector<vk::CooperativeMatrixPropertiesKHR> {});
    }
    if (output.integer_dot_product)
    {
      output.integer_dot_product_properties =
        physical_device
          .getProperties2<
            vk::PhysicalDeviceProperties2,
            vk::PhysicalDeviceShaderIntegerDotProductProperties
          >()
          .get<vk::PhysicalDeviceShaderIntegerDotProductProperties>();
      output.integer_dot_product_properties.pNext = nullptr;
    }
    return output;
  }

  [[nodiscard]]
  static
  auto
  restrict_compute_capabilities(
    compute_capabilities support, const enabled_device_features& enabled)
    -> compute_capabilities
  {
    if (!enabled.subgroup_size_control)
    {
      support.subgroup_size_control  = false;
      support.compute_full_subgroups = false;
    }
    support.subgroup_extended_types =
      support.subgroup_extended_types && enabled.subgroup_extended_types;
    support.subgroup_uniform_control_flow =
      support.subgroup_uniform_control_flow &&
      enabled.subgroup_uniform_control_flow;
    support.maximal_reconvergence =
      support.maximal_reconvergence && enabled.maximal_reconvergence;
    support.subgroup_partitioned =
      support.subgroup_partitioned && enabled.subgroup_partitioned;
    support.cooperative_matrix =
      support.cooperative_matrix && enabled.cooperative_matrix;
    support.integer_dot_product =
      support.integer_dot_product && enabled.integer_dot_product;
    if (!enabled.int64_atomics)
    {
      support.buffer_int64_atomics = false;
      support.shared_int64_atomics = false;
    }
    if (!enabled.float_atomics)
    {
      support.buffer_float32_atomic_add             = false;
      support.shared_float32_atomic_add             = false;
      support.buffer_float32_atomic_minimum_maximum = false;
      support.shared_float32_atomic_minimum_maximum = false;
    }
    support.workgroup_memory_explicit_layout =
      support.workgroup_memory_explicit_layout &&
      enabled.workgroup_memory_explicit_layout;
    support.maintenance9 = support.maintenance9 && enabled.maintenance9;
    support.shader_int64 =
      support.shader_int64 &&
      (enabled.buffer_device_address || enabled.descriptor_heap);
    support.shader_float64 = support.shader_float64 && enabled.float64;
    support.shader_float16 = support.shader_float16 && enabled.float16;
    support.storage_buffer_16_bit_access =
      support.storage_buffer_16_bit_access &&
      enabled.storage_buffer_16_bit_access;
    return support;
  }

  [[nodiscard]]
  static
  auto
  supports_requested_features(
    const vk::raii::PhysicalDevice& physical_device,
    const device_feature_requests&  features,
    const compute_capabilities&     compute) -> bool
  {
    const auto available = physical_device.getFeatures2<
      vk::PhysicalDeviceFeatures2,
      vk::PhysicalDeviceVulkan12Features,
      vk::PhysicalDeviceVulkan13Features,
      vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT,
      vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT,
      vk::PhysicalDeviceShaderObjectFeaturesEXT
    >();

    const auto& f2  = available.get<vk::PhysicalDeviceFeatures2>().features;
    const auto& v12 = available.get<vk::PhysicalDeviceVulkan12Features>();
    const auto& v13 = available.get<vk::PhysicalDeviceVulkan13Features>();
    const auto& eds =
      available.get<vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT>();

    if (
      features.sampler_anisotropy == capability_requirement::required &&
      f2.samplerAnisotropy != vk::True)
    {
      return false;
    }
    if (
      features.sample_rate_shading == capability_requirement::required &&
      f2.sampleRateShading != vk::True)
    {
      return false;
    }
    if (
      features.dynamic_rendering == capability_requirement::required &&
      v13.dynamicRendering != vk::True)
    {
      return false;
    }
    if (
      features.synchronization2 == capability_requirement::required &&
      v13.synchronization2 != vk::True)
    {
      return false;
    }
    if (
      features.maintenance4 == capability_requirement::required &&
      v13.maintenance4 != vk::True)
    {
      return false;
    }
    if (
      features.zero_initialize_workgroup_memory ==
        capability_requirement::required &&
      v13.shaderZeroInitializeWorkgroupMemory != vk::True)
    {
      return false;
    }
    if (
      features.extended_dynamic_state == capability_requirement::required &&
      eds.extendedDynamicState != vk::True)
    {
      return false;
    }
    if (
      features.timeline_semaphore == capability_requirement::required &&
      v12.timelineSemaphore != vk::True)
    {
      return false;
    }
    if (
      features.host_query_reset == capability_requirement::required &&
      v12.hostQueryReset != vk::True)
    {
      return false;
    }
    if (
      features.descriptor_indexing == capability_requirement::required &&
      v12.descriptorIndexing != vk::True)
    {
      return false;
    }
    if (
      features.buffer_device_address == capability_requirement::required &&
      (v12.bufferDeviceAddress != vk::True || f2.shaderInt64 != vk::True))
    {
      return false;
    }
    if (
      features.vulkan_memory_model == capability_requirement::required &&
      (v12.vulkanMemoryModel != vk::True ||
        v12.vulkanMemoryModelDeviceScope != vk::True))
    {
      return false;
    }
    if (
      features.graphics_pipeline_library == capability_requirement::required &&
      available.get<vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT>()
          .graphicsPipelineLibrary != vk::True)
    {
      return false;
    }
    if (
      features.shader_object == capability_requirement::required &&
      available.get<vk::PhysicalDeviceShaderObjectFeaturesEXT>().shaderObject !=
        vk::True)
    {
      return false;
    }
    const auto missing =
      [](capability_requirement requirement, bool supported) -> bool {
      return requirement == capability_requirement::required && !supported;
    };
    if (
      missing(features.subgroup_size_control, compute.subgroup_size_control) ||
      missing(features.float64, compute.shader_float64) ||
      missing(features.float16, compute.shader_float16) ||
      missing(
        features.storage_buffer_16_bit_access,
        compute.storage_buffer_16_bit_access) ||
      missing(
        features.subgroup_extended_types, compute.subgroup_extended_types) ||
      missing(
        features.subgroup_uniform_control_flow,
        compute.subgroup_uniform_control_flow) ||
      missing(features.maximal_reconvergence, compute.maximal_reconvergence) ||
      missing(features.subgroup_partitioned, compute.subgroup_partitioned) ||
      missing(features.cooperative_matrix, compute.cooperative_matrix) ||
      missing(features.integer_dot_product, compute.integer_dot_product) ||
      missing(features.int64_atomics, any_int64_atomics(compute)) ||
      missing(features.float_atomics, any_float_atomics(compute)) ||
      missing(
        features.workgroup_memory_explicit_layout,
        compute.workgroup_memory_explicit_layout) ||
      missing(features.maintenance9, compute.maintenance9))
    {
      return false;
    }

    return true;
  }

  [[nodiscard]]
  static
  auto
  find_graphics_present_qf(
    const vk::raii::PhysicalDevice& physical_device,
    const vk::raii::SurfaceKHR&     surface) -> std::optional<std::uint32_t>
  {
    const auto properties = physical_device.getQueueFamilyProperties();
    for (std::size_t property_index : std::views::indices(properties.size()))
    {
      const bool graphics = static_cast<bool>(
        properties[ property_index ].queueFlags & vk::QueueFlagBits::eGraphics);
      const bool present =
        static_cast<bool>(physical_device.getSurfaceSupportKHR(
          static_cast<std::uint32_t>(property_index), surface));
      if (graphics && present) { return property_index; }
    }
    return std::nullopt;
  }

  [[nodiscard]]
  static
  auto
  find_graphics_qf(const vk::raii::PhysicalDevice& physical_device)
    -> std::optional<std::uint32_t>
  {
    const auto properties = physical_device.getQueueFamilyProperties();
    for (std::size_t property_index : std::views::indices(properties.size()))
    {
      if (properties[ property_index ].queueFlags & vk::QueueFlagBits::eGraphics)
      {
        return property_index;
      }
    }
    return std::nullopt;
  }

  [[nodiscard]]
  static
  auto
  find_dedicated_transfer_qf(const vk::raii::PhysicalDevice& physical_device)
    -> std::optional<std::uint32_t>
  {
    const auto properties = physical_device.getQueueFamilyProperties();
    for (std::size_t property_index : std::views::indices(properties.size()))
    {
      const auto flags = properties[ property_index ].queueFlags;
      const bool transfer =
        static_cast<bool>(flags & vk::QueueFlagBits::eTransfer);
      const bool graphics_or_compute = static_cast<bool>(
        flags & (vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute));
      if (transfer && !graphics_or_compute) { return property_index; }
    }
    return std::nullopt;
  }

  [[nodiscard]]
  static
  auto
  get_max_usable_msaa_count(const vk::raii::PhysicalDevice& physical_device)
    -> vk::SampleCountFlagBits
  {
    const auto properties = physical_device.getProperties();
    const auto counts =
      properties.limits.framebufferColorSampleCounts &
      properties.limits.framebufferDepthSampleCounts;

    if (counts & vk::SampleCountFlagBits::e64)
    {
      return vk::SampleCountFlagBits::e64;
    }
    if (counts & vk::SampleCountFlagBits::e32)
    {
      return vk::SampleCountFlagBits::e32;
    }
    if (counts & vk::SampleCountFlagBits::e16)
    {
      return vk::SampleCountFlagBits::e16;
    }
    if (counts & vk::SampleCountFlagBits::e8)
    {
      return vk::SampleCountFlagBits::e8;
    }
    if (counts & vk::SampleCountFlagBits::e4)
    {
      return vk::SampleCountFlagBits::e4;
    }
    if (counts & vk::SampleCountFlagBits::e2)
    {
      return vk::SampleCountFlagBits::e2;
    }

    return vk::SampleCountFlagBits::e1;
  }

  [[nodiscard]]
  static
  auto
  resolve_pipeline_mode(
    pipeline_persistence_request                         request,
    const vk::PhysicalDevicePipelineBinaryPropertiesKHR& props)
    -> pipeline_persistence_mode
  {
    if (request == pipeline_persistence_request::pipeline_cache)
    {
      return pipeline_persistence_mode::pipeline_cache;
    }
    if (
      props.pipelineBinaryPrefersInternalCache == vk::True &&
      props.pipelineBinaryInternalCache == vk::True)
    {
      return pipeline_persistence_mode::internal_binary;
    }
    return pipeline_persistence_mode::application_binary;
  }

  [[nodiscard]]
  static
  auto
  profile_is_viable(
    const vk::raii::PhysicalDevice&   physical,
    const device_extensions&          extensions,
    const device_profile&             profile,
    const device_requirements&        requirements,
    std::optional<diagnostic_buffer&> diagnostics) -> bool
  {
    if (physical.getProperties().apiVersion < requirements.min_api_version)
    {
      return false;
    }
    if (!extensions.contains_all(requirements.extra_extensions))
    {
      return false;
    }
    if (
      !supports_requested_features(
        physical,
        profile.features,
        query_compute_capabilities(physical, extensions)))
    {
      return false;
    }
    if (profile.descriptor == descriptor_binding_request::heap)
    {
      if (!descriptor_heap_supported(physical, extensions))
      {
        if (diagnostics.has_value())
        {
          diagnostics->report(
            diagnostic_severity::info,
            std::nullopt,
            std::source_location::current(),
            "profile '{}': heap not supported",
            profile.name);
        }
        return false;
      }
    }
    const auto features = physical.getFeatures2<
      vk::PhysicalDeviceFeatures2,
      vk::PhysicalDeviceVulkan12Features,
      vk::PhysicalDevicePipelineBinaryFeaturesKHR
    >();
    if (
      features.get<vk::PhysicalDeviceVulkan12Features>().bufferDeviceAddress !=
        vk::True ||
      features.get<vk::PhysicalDeviceFeatures2>().features.shaderInt64 !=
        vk::True)
    {
      if (diagnostics.has_value())
      {
        diagnostics->report(
          diagnostic_severity::info,
          std::nullopt,
          std::source_location::current(),
          "profile '{}': heap requires bufferDeviceAddress",
          profile.name);
      }
      return false;
    }

    if (profile.pipeline == pipeline_persistence_request::pipeline_binary)
    {
      if (!extensions.contains(vk::KHRPipelineBinaryExtensionName))
      {
        if (diagnostics.has_value())
        {
          diagnostics->report(
            diagnostic_severity::info,
            std::nullopt,
            std::source_location::current(),
            "profile '{}': pipeline binary extension missing",
            profile.name);
        }
        return false;
      }

      if (
        features.get<vk::PhysicalDevicePipelineBinaryFeaturesKHR>()
          .pipelineBinaries != vk::True)
      {
        if (diagnostics.has_value())
        {
          diagnostics->report(
            diagnostic_severity::info,
            std::nullopt,
            std::source_location::current(),
            "profile '{}': pipelineBinaries feature missing",
            profile.name);
        }
        return false;
      }
    }

    if (!requirements.require_present && !find_graphics_qf(physical).has_value())
    {
      return false;
    }

    return true;
  }

  [[nodiscard]]
  static
  auto
  resolve_enabled_features(
    const device_profile&             profile,
    const vk::raii::PhysicalDevice&   physical,
    const compute_capabilities&       compute,
    std::optional<diagnostic_buffer&> diagnostics) -> enabled_device_features
  {
    enabled_device_features enabled {};

    auto apply =
      [ & ](
        capability_requirement requirement,
        bool                   supported,
        std::string_view       field_name) -> bool {
      if (requirement == capability_requirement::required) { return true; }
      if (requirement == capability_requirement::preferred)
      {
        if (!supported && diagnostics.has_value())
        {
          diagnostics->report(
            diagnostic_severity::info,
            std::nullopt,
            std::source_location::current(),
            "profile '{}': preferred {} unavailable",
            profile.name,
            field_name);
        }
        return supported;
      }
      return false;
    };

    const auto core = physical.getFeatures2<
      vk::PhysicalDeviceFeatures2,
      vk::PhysicalDeviceVulkan12Features,
      vk::PhysicalDeviceVulkan13Features,
      vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT,
      vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT,
      vk::PhysicalDeviceShaderObjectFeaturesEXT
    >();
    const auto& f2  = core.get<vk::PhysicalDeviceFeatures2>().features;
    const auto& v12 = core.get<vk::PhysicalDeviceVulkan12Features>();
    const auto& v13 = core.get<vk::PhysicalDeviceVulkan13Features>();
    const auto& eds =
      core.get<vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT>();

    enabled.sampler_anisotropy = apply(
      profile.features.sampler_anisotropy,
      f2.samplerAnisotropy == vk::True,
      "sampler_anisotropy");
    enabled.sample_rate_shading = apply(
      profile.features.sample_rate_shading,
      f2.sampleRateShading == vk::True,
      "sample_rate_shading");
    enabled.dynamic_rendering = apply(
      profile.features.dynamic_rendering,
      v13.dynamicRendering == vk::True,
      "dynamic_rendering");
    enabled.synchronization2 = apply(
      profile.features.synchronization2,
      v13.synchronization2 == vk::True,
      "synchronization2");
    enabled.maintenance4 = apply(
      profile.features.maintenance4,
      v13.maintenance4 == vk::True,
      "maintenance4");
    enabled.maintenance9 = apply(
      profile.features.maintenance9, compute.maintenance9, "maintenance9");
    enabled.zero_initialize_workgroup_memory = apply(
      profile.features.zero_initialize_workgroup_memory,
      v13.shaderZeroInitializeWorkgroupMemory == vk::True,
      "zero_initialize_workgroup_memory");
    enabled.extended_dynamic_state = apply(
      profile.features.extended_dynamic_state,
      eds.extendedDynamicState == vk::True,
      "extended_dynamic_state");
    enabled.timeline_semaphore = apply(
      profile.features.timeline_semaphore,
      v12.timelineSemaphore == vk::True,
      "timeline_semaphore");
    enabled.host_query_reset = apply(
      profile.features.host_query_reset,
      v12.hostQueryReset == vk::True,
      "host_query_reset");
    enabled.descriptor_indexing = apply(
      profile.features.descriptor_indexing,
      v12.descriptorIndexing == vk::True,
      "descriptor_indexing");
    enabled.buffer_device_address = apply(
      profile.features.buffer_device_address,
      v12.bufferDeviceAddress == vk::True,
      "buffer_device_address");
    enabled.vulkan_memory_model = apply(
      profile.features.vulkan_memory_model,
      v12.vulkanMemoryModel == vk::True &&
        v12.vulkanMemoryModelDeviceScope == vk::True,
      "vulkan_memory_model");
    enabled.graphics_pipeline_library = apply(
      profile.features.graphics_pipeline_library,
      core.get<vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT>()
          .graphicsPipelineLibrary == vk::True,
      "graphics_pipeline_library");
    enabled.shader_object = apply(
      profile.features.shader_object,
      core.get<vk::PhysicalDeviceShaderObjectFeaturesEXT>().shaderObject ==
        vk::True,
      "shader_object");
    enabled.subgroup_size_control = apply(
      profile.features.subgroup_size_control,
      compute.subgroup_size_control,
      "subgroup_size_control");
    enabled.subgroup_extended_types = apply(
      profile.features.subgroup_extended_types,
      compute.subgroup_extended_types,
      "subgroup_extended_types");
    enabled.subgroup_uniform_control_flow = apply(
      profile.features.subgroup_uniform_control_flow,
      compute.subgroup_uniform_control_flow,
      "subgroup_uniform_control_flow");
    enabled.maximal_reconvergence = apply(
      profile.features.maximal_reconvergence,
      compute.maximal_reconvergence,
      "maximal_reconvergence");
    enabled.subgroup_partitioned = apply(
      profile.features.subgroup_partitioned,
      compute.subgroup_partitioned,
      "subgroup_partitioned");
    enabled.cooperative_matrix = apply(
      profile.features.cooperative_matrix,
      compute.cooperative_matrix,
      "cooperative_matrix");
    enabled.integer_dot_product = apply(
      profile.features.integer_dot_product,
      compute.integer_dot_product,
      "integer_dot_product");
    enabled.int64_atomics = apply(
      profile.features.int64_atomics,
      any_int64_atomics(compute),
      "int64_atomics");
    enabled.float_atomics = apply(
      profile.features.float_atomics,
      any_float_atomics(compute),
      "float_atomics");
    enabled.workgroup_memory_explicit_layout = apply(
      profile.features.workgroup_memory_explicit_layout,
      compute.workgroup_memory_explicit_layout,
      "workgroup_memory_explicit_layout");
    enabled.float64 =
      apply(profile.features.float64, compute.shader_float64, "float64");
    enabled.float16 =
      apply(profile.features.float16, compute.shader_float16, "float16");
    enabled.storage_buffer_16_bit_access = apply(
      profile.features.storage_buffer_16_bit_access,
      compute.storage_buffer_16_bit_access,
      "storage_buffer_16_bit_access");

    enabled.descriptor_heap =
      profile.descriptor == descriptor_binding_request::heap;
    enabled.pipeline_binary =
      profile.pipeline == pipeline_persistence_request::pipeline_binary;
    if (enabled.descriptor_heap) { enabled.buffer_device_address = true; }
    return enabled;
  }

  [[nodiscard]]
  static
  auto
  derive_device_extensions(
    const enabled_device_features& enabled,
    const compute_capabilities&    compute,
    std::span<const char* const>   extra) -> std::vector<const char*>
  {
    std::vector<const char*> names {std::from_range, extra};
    auto                     push_unique = [ & ](const char* name) -> void {
      if (
        !std::ranges::contains(
          names,
          std::string_view {name},
          [](const char* value) -> std::string_view {
            return std::string_view {value};
          }))
      {
        names.push_back(name);
      }
    };
    if (enabled.extended_dynamic_state)
    {
      push_unique(vk::EXTExtendedDynamicStateExtensionName);
    }
    if (enabled.graphics_pipeline_library)
    {
      push_unique(vk::KHRPipelineLibraryExtensionName);
      push_unique(vk::EXTGraphicsPipelineLibraryExtensionName);
    }
    if (enabled.shader_object)
    {
      push_unique(vk::EXTShaderObjectExtensionName);
    }
    if (enabled.descriptor_heap)
    {
      push_unique(vk::EXTDescriptorHeapExtensionName);
    }
    if (enabled.pipeline_binary)
    {
      push_unique(vk::KHRPipelineBinaryExtensionName);
    }
    if (compute.subgroup_uniform_control_flow)
    {
      push_unique(vk::KHRShaderSubgroupUniformControlFlowExtensionName);
    }
    if (compute.maximal_reconvergence)
    {
      push_unique(vk::KHRShaderMaximalReconvergenceExtensionName);
    }
    if (compute.subgroup_partitioned)
    {
      push_unique(vk::EXTShaderSubgroupPartitionedExtensionName);
    }
    if (compute.cooperative_matrix)
    {
      push_unique(vk::KHRCooperativeMatrixExtensionName);
    }
    if (any_float_atomics(compute))
    {
      push_unique(vk::EXTShaderAtomicFloatExtensionName);
    }
    if (any_float_minimum_maximum(compute))
    {
      push_unique(vk::EXTShaderAtomicFloat2ExtensionName);
    }
    if (compute.workgroup_memory_explicit_layout)
    {
      push_unique(vk::KHRWorkgroupMemoryExplicitLayoutExtensionName);
    }
    if (enabled.maintenance9) { push_unique(vk::KHRMaintenance9ExtensionName); }
    return names;
  }

  vk::raii::PhysicalDevice     physical_device_ {nullptr};
  vk::raii::Device             device_ {nullptr};
  vk::raii::Queue              graphics_queue_ {nullptr};
  vk::raii::Queue              transfer_queue_ {nullptr};
  vma_policy                   allocator_ {};
  std::uint32_t                graphics_qf_index_ {~0U};
  std::uint32_t                transfer_qf_index_ {~0U};
  vk::SampleCountFlagBits      msaa_samples_ {vk::SampleCountFlagBits::e1};
  bool                         graphics_pipeline_library_fast_linking_ {false};
  // there are 3 bytes of padding here, so possible new free 3 byte member here
  vk::DeviceSize               min_uniform_buffer_offset_alignment_ {1UZ};
  selected_device_capabilities selected_ {};
};

} // namespace vkpp
