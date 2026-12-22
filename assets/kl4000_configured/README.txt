Kinematic mechanism export. Mesh coordinates and translations use metres; joint angles use radians.
Move this whole directory to retain all mesh and editable project references.
Open project.json to edit; original CAD-frame meshes are in parts/.
URDF link-frame meshes are in meshes/. cad_world preserves the imported assembly zero pose.
No inertia, collision geometry, calibration, optical validation, or actuator dynamics are supplied.
URDF effort=0 and velocity=0 are unspecified placeholders; set measured device limits before control/planning.
