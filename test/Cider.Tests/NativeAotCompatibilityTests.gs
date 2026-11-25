package Cider.Tests

import Cider
import Cider.Native
import System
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

    private func FindAssemblyMetadata(assembly Assembly, key string) string? {
        for attr in assembly.GetCustomAttributes[AssemblyMetadataAttribute]() {
            if attr.Key == key {
                return attr.Value
            }
        }
        return nil
    }
}
