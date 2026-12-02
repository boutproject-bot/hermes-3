#include "gtest/gtest.h"

#include "fake_mesh_fixture.hxx"
#include "test_extras.hxx" // FakeMesh

using FakeMeshSourceTest = FakeMeshFixture;

// Mesh::isUnstructured caches the flag; FakeMesh must drop the cache when
// the grid data source is replaced
TEST_F(FakeMeshSourceTest, SetGridDataSourceResetsUnstructuredFlag) {
  auto* fake_mesh = static_cast<FakeMesh*>(bout::globals::mesh);

  fake_mesh->setGridDataSource(new FakeGridDataSource({{"unstructured", 0}}));
  EXPECT_FALSE(bout::globals::mesh->isUnstructured()); // caches false

  fake_mesh->setGridDataSource(new FakeGridDataSource({{"unstructured", 1}}));
  EXPECT_TRUE(bout::globals::mesh->isUnstructured());

  fake_mesh->setGridDataSource(new FakeGridDataSource({{"unstructured", 0}}));
  EXPECT_FALSE(bout::globals::mesh->isUnstructured());
}
