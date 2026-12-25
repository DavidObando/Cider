package Cider.Tests

import Cider
import Cider.Native
import System
import System.Linq
import System.Reflection
import Xunit

public class NativeAotCompatibilityTests {
    @Fact
    public func CoreLibrary_DeclaresIsTrimmableAndIsAotCompatibleMetadata() {
        let asm = typeof(DecisionClient).Assembly
        Assert.Equal("True", FindAssemblyMetadata(asm, "IsTrimmable"))
        Assert.Equal("True", FindAssemblyMetadata(asm, "IsAotCompatible"))
    }

    @Fact
    public func NativeLibrary_DeclaresIsTrimmableAndIsAotCompatibleMetadata() {
        let asm = typeof(LlamaCppInterop).Assembly
        Assert.Equal("True", FindAssemblyMetadata(asm, "IsTrimmable"))
        Assert.Equal("True", FindAssemblyMetadata(asm, "IsAotCompatible"))
    }

    // ADR-0014: C# hosts do not get the G# runtime assemblies that a .gsproj references implicitly.
    @Fact
    public func ShippedLibraries_DoNotNeedAGsharpRuntime() {
        let assemblies = []Assembly{typeof(DecisionClient).Assembly, typeof(LlamaCppInterop).Assembly}
        for asm in assemblies {
            let names = asm.GetReferencedAssemblies().Select(reference -> reference.Name ?? "")
            Assert.DoesNotContain(names, name -> name.StartsWith("Gsharp.", StringComparison.OrdinalIgnoreCase))
        }
    }

    private func FindAssemblyMetadata(assembly Assembly, key string) string? {
        for attr in assembly.GetCustomAttributes[AssemblyMetadataAttribute]() {
            if attr.Key == key {
                return attr.Value
            }
        }
        return nil
    }
}
