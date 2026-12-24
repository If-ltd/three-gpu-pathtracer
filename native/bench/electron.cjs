// Isolated benchmark with no preload, remote URL, Studio account or server.
const { app, BrowserWindow } = require( 'electron' );
const path = require( 'node:path' );
const fs = require( 'node:fs' );
const dir = path.resolve( process.argv[ 2 ] || 'native/target/bench' );
app.setPath( 'userData', path.join( dir, 'profile' ) );
app.whenReady().then( async () => {

	app.dock?.hide();
	setTimeout( () => app.exit( 1 ), 180000 ).unref();
	const win = new BrowserWindow( { show: false, webPreferences: {
		backgroundThrottling: false, sandbox: true, contextIsolation: true, nodeIntegration: false,
	} } );
	win.webContents.on( 'console-message', ( { level, message } ) => {

		if ( level === 'error' ) console.error( message.slice( 0, 600 ) );

	} );
	await win.loadFile( path.join( dir, 'index.html' ) );
	for ( const name of [ 'simple', 'product' ] ) {

		for ( const backend of [ 'webgpu', 'studio' ] ) {

			const result = await win.webContents.executeJavaScript( 'window.benchmark(' + JSON.stringify( name ) + ',' + JSON.stringify( backend ) + ')' );
			if ( result.error ) throw new Error( result.error );
			const { pixels, reference, ...metrics } = result;
			const file = path.join( dir, name + '-' + backend );
			if ( reference ) fs.writeFileSync( file + '-reference.f32', new Uint8Array( reference ) );
			fs.writeFileSync( file + '.f32', new Uint8Array( pixels ) );
			fs.writeFileSync( file + '.json', JSON.stringify( { ...metrics, electron: process.versions.electron } ) );
			console.log( JSON.stringify( metrics ) );

		}

	}
	app.quit();

} ).catch( error => { console.error( error ); app.exit( 1 ); } );
