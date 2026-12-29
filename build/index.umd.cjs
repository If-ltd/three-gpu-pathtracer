(function (global, factory) {
	typeof exports === 'object' && typeof module !== 'undefined' ? factory(exports, require('three')) :
	typeof define === 'function' && define.amd ? define(['exports', 'three'], factory) :
	(global = typeof globalThis !== 'undefined' ? globalThis : global || self, factory(global.ThreePathTracer = global.ThreePathTracer || {}, global.THREE));
})(this, (function (exports, three) { 'use strict';

	class PhysicalCamera extends three.PerspectiveCamera {

		set bokehSize( size ) {

			this.fStop = this.getFocalLength() / size;

		}

		get bokehSize() {

			return this.getFocalLength() / this.fStop;

		}

		constructor( ...args ) {

			super( ...args );
			this.fStop = 1.4;
			this.apertureBlades = 0;
			this.apertureRotation = 0;
			this.focusDistance = 25;
			this.anamorphicRatio = 1;

		}

		copy( source, recursive ) {

			super.copy( source, recursive );

			this.fStop = source.fStop;
			this.apertureBlades = source.apertureBlades;
			this.apertureRotation = source.apertureRotation;
			this.focusDistance = source.focusDistance;
			this.anamorphicRatio = source.anamorphicRatio;

			return this;

		}

	}

	class EquirectCamera extends three.Camera {

		constructor() {

			super();

			this.isEquirectCamera = true;

		}

	}

	// TODO: this should extend IESSpotLight, but the class is only exported from "three/webgpu" and
	// the node library resolves light nodes by exact constructor so a subclass would not rasterize
	class PhysicalSpotLight extends three.SpotLight {

		constructor( ...args ) {

			super( ...args );

			this.iesMap = null;
			this.radius = 0;

		}

		copy( source, recursive ) {

			super.copy( source, recursive );

			this.iesMap = source.iesMap;
			this.radius = source.radius;

			return this;

		}

	}

	class ShapedAreaLight extends three.RectAreaLight {

		constructor( ...args ) {

			super( ...args );
			this.isCircular = false;

		}

		copy( source, recursive ) {

			super.copy( source, recursive );

			this.isCircular = source.isCircular;

			return this;

		}

	}

	const _uv = new three.Vector2();
	const _coord = new three.Vector2();
	const _polar = new three.Spherical();
	const _color = new three.Color();
	class ProceduralEquirectTexture extends three.DataTexture {

		constructor( width = 512, height = 512 ) {

			super(
				new Uint16Array( width * height * 4 ),
				width, height, three.RGBAFormat, three.HalfFloatType, three.EquirectangularReflectionMapping,
				three.RepeatWrapping, three.ClampToEdgeWrapping, three.LinearFilter, three.LinearFilter,
			);

			this.generationCallback = null;

		}

		update() {

			this.dispose();
			this.needsUpdate = true;

			const { data, width, height } = this.image;
			for ( let x = 0; x < width; x ++ ) {

				for ( let y = 0; y < height; y ++ ) {

					_coord.set( width, height );

					_uv.set( x / width, y / height );
					_uv.x -= 0.5;
					_uv.y = 1.0 - _uv.y;

					_polar.theta = _uv.x * 2.0 * Math.PI;
					_polar.phi = _uv.y * Math.PI;
					_polar.radius = 1.0;

					this.generationCallback( _polar, _uv, _coord, _color );

					const i = y * width + x;
					const i4 = 4 * i;
					data[ i4 + 0 ] = three.DataUtils.toHalfFloat( _color.r );
					data[ i4 + 1 ] = three.DataUtils.toHalfFloat( _color.g );
					data[ i4 + 2 ] = three.DataUtils.toHalfFloat( _color.b );
					data[ i4 + 3 ] = three.DataUtils.toHalfFloat( 1.0 );

				}

			}

		}

		copy( other ) {

			super.copy( other );
			this.generationCallback = other.generationCallback;
			return this;

		}

	}

	const _direction = new three.Vector3();
	class GradientEquirectTexture extends ProceduralEquirectTexture {

		constructor( resolution = 512 ) {

			super( resolution, resolution );

			this.topColor = new three.Color().set( 0xffffff );
			this.bottomColor = new three.Color().set( 0x000000 );
			this.exponent = 2;
			this.generationCallback = ( polar, uv, coord, color ) => {

				_direction.setFromSpherical( polar );

				const t = _direction.y * 0.5 + 0.5;
				color.lerpColors( this.bottomColor, this.topColor, t ** this.exponent );

			};

		}

		copy( other ) {

			super.copy( other );

			this.topColor.copy( other.topColor );
			this.bottomColor.copy( other.bottomColor );
			return this;

		}

	}

	class FogVolumeMaterial extends three.MeshStandardMaterial {

		constructor( params ) {

			super( params );

			this.isFogVolumeMaterial = true;

			this.density = 0.015;
			this.scatterAnisotropy = 0.0;
			this.emissive = new three.Color();
			this.emissiveIntensity = 0.0;
			this.opacity = 0.15;
			this.transparent = true;
			this.roughness = 1.0;
			this.metalness = 0.0;

			this.setValues( params );

		}

	}

	// objects

	exports.EquirectCamera = EquirectCamera;
	exports.FogVolumeMaterial = FogVolumeMaterial;
	exports.GradientEquirectTexture = GradientEquirectTexture;
	exports.PhysicalCamera = PhysicalCamera;
	exports.PhysicalSpotLight = PhysicalSpotLight;
	exports.ProceduralEquirectTexture = ProceduralEquirectTexture;
	exports.ShapedAreaLight = ShapedAreaLight;

	Object.defineProperty(exports, '__esModule', { value: true });

}));
//# sourceMappingURL=index.umd.cjs.map
